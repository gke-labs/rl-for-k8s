"""`rl-scheduler`: a Kubernetes scheduler driven by the trained policy.

Kubernetes only binds a pod when its `spec.schedulerName` names a running
scheduler, so swapping schedulers is a matter of which names this process
serves:

- secondary mode: `--scheduler-name rl-scheduler`, next to kube-scheduler.
  Pods opt in with `spec.schedulerName: rl-scheduler`.
- replace mode: `--scheduler-name default-scheduler --scheduler-name
  rl-scheduler`, with kube-scheduler's static pod removed (see
  `deploy/kind-up.sh --mode replace`).

Loop:
1. A watch on all pods wakes the loop when a pod addressed to us is pending,
   or when any pod is deleted (capacity freed).
2. Wait for the burst to settle (`--batch-window`, capped at
   `--max-batch-wait`), so pods created together are placed together. The
   policy places a whole batch in one shot (DESIGN.md sec 2).
3. Re-list pending pods, nodes and bound pods with a consistent read, and
   schedule up to `max_pods` pods per batch with best-of-K + oracle check
   (`PolicyScheduler`), redrawing up to `--attempts` times. If nothing passes
   the check, use `best_fit_decreasing`, which may leave pods Pending. Pods
   that fit on no node even alone are set aside first, so they cannot
   spoil the batch.
4. Bind each placed pod (Binding subresource) and emit a `Scheduled` event.
   Pods left unplaced get `PodScheduled=False/Unschedulable` and a
   `FailedScheduling` event, and are retried with exponential backoff.
   The backoff resets when a pod is deleted.

Each batch is logged as one JSON line (`"msg": "batch"`) holding the
decision, so it can be checked against the cluster afterwards
(`deploy/verify.sh`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import queue
import socket
import threading
import time

from schedgym.constraints import UNASSIGNED, validate_assignment
from schedgym.k8s.adapter import cluster_from_api, is_pending_for, pod_key
from schedgym.types import ClusterBatch

log = logging.getLogger("rl-scheduler")

DEFAULT_CHECKPOINT = "runs/si3_L3_si30_ppo_kl0.5/checkpoints/si.pkl"


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _fits_alone(cluster: ClusterBatch, i: int) -> bool:
    """Whether pod `i` has some legal node with every other batch pod unplaced.
    Required pod affinity is ignored here: its partner may be in the batch."""
    for j in range(len(cluster.nodes)):
        assignment = [UNASSIGNED] * len(cluster.pods)
        assignment[i] = j
        violations = validate_assignment(cluster, assignment).violations
        if all(v.kind == "pod_affinity" for v in violations):
            return True
    return False


class Backoff:
    """Per-pod exponential retry delay for pods that could not be placed."""

    def __init__(self, initial: float = 1.0, maximum: float = 30.0):
        self.initial, self.maximum = initial, maximum
        self._state: dict[str, tuple[float, float]] = {}  # uid -> (delay, not_before)

    def failed(self, uid: str) -> None:
        delay = self._state.get(uid, (self.initial / 2, 0.0))[0] * 2
        delay = min(delay, self.maximum)
        self._state[uid] = (delay, time.monotonic() + delay)

    def ready(self, uid: str) -> bool:
        return time.monotonic() >= self._state.get(uid, (0.0, 0.0))[1]

    def forget(self, uid: str) -> None:
        self._state.pop(uid, None)

    def reset(self) -> None:
        self._state.clear()

    def next_due(self) -> float | None:
        if not self._state:
            return None
        return max(0.0, min(nb for _, nb in self._state.values()) - time.monotonic())


class RLKubeScheduler:
    def __init__(
        self,
        api_client,
        policy,
        scheduler_names: list[str],
        batch_window: float = 1.0,
        max_batch_wait: float = 5.0,
        resync_period: float = 30.0,
        attempts: int = 3,
    ):
        from kubernetes import client

        self.api_client = api_client
        self.core = client.CoreV1Api(api_client)
        self.events = client.EventsV1Api(api_client)
        self.policy = policy
        self.scheduler_names = list(scheduler_names)
        self.batch_window = batch_window
        self.max_batch_wait = max_batch_wait
        self.resync_period = resync_period
        self.attempts = attempts
        self.backoff = Backoff()
        self.wakeups: queue.Queue[str] = queue.Queue()
        self.identity = f"{socket.gethostname()}_{os.getpid()}"
        self.batches = 0

    # ---------------------------------------------------------------- watch

    def _watch_pods(self) -> None:
        from kubernetes import watch

        while True:
            try:
                w = watch.Watch()
                for event in w.stream(
                    self.core.list_pod_for_all_namespaces, timeout_seconds=300, _request_timeout=330
                ):
                    pod = self.api_client.sanitize_for_serialization(event["object"])
                    if event["type"] == "DELETED":
                        self.backoff.forget(pod["metadata"].get("uid", ""))
                        self.backoff.reset()  # capacity freed: retry everything now
                        self.wakeups.put("deleted")
                    elif is_pending_for(pod, self.scheduler_names):
                        self.wakeups.put("pending")
            except Exception as exc:  # reconnect on any watch failure
                log.warning("pod watch failed, restarting: %s", exc)
                time.sleep(1.0)

    def _wait_for_batch(self) -> None:
        """Block until there is something to do, then let the burst settle."""
        timeout = self.resync_period
        due = self.backoff.next_due()
        if due is not None:
            timeout = min(timeout, due + 0.05)
        try:
            self.wakeups.get(timeout=timeout)
        except queue.Empty:
            return  # periodic resync / backoff expiry
        start = time.monotonic()
        while time.monotonic() - start < self.max_batch_wait:
            try:
                self.wakeups.get(timeout=self.batch_window)
            except queue.Empty:
                break  # quiet for batch_window: the burst is over

    # ---------------------------------------------------------------- state

    def _list(self):
        pods = self.api_client.sanitize_for_serialization(self.core.list_pod_for_all_namespaces()).get("items", [])
        nodes = self.api_client.sanitize_for_serialization(self.core.list_node()).get("items", [])
        return pods, nodes

    def pending_pods(self, pods: list[dict]) -> list[dict]:
        pending = [
            p for p in pods if is_pending_for(p, self.scheduler_names) and self.backoff.ready(p["metadata"]["uid"])
        ]
        # Higher priority first, then oldest first (like kube-scheduler's queue).
        pending.sort(
            key=lambda p: (-(p["spec"].get("priority") or 0), p["metadata"].get("creationTimestamp") or "")
        )
        return pending

    # ------------------------------------------------------------- schedule

    def schedule_once(self) -> int:
        """Schedule everything currently pending. Returns pods bound."""
        bound_total = 0
        attempted: set[str] = set()
        while True:
            pods, nodes = self._list()
            pending = [p for p in self.pending_pods(pods) if p["metadata"]["uid"] not in attempted]
            if not pending:
                return bound_total
            chunk = pending[: self.policy.max_pods]
            attempted.update(p["metadata"]["uid"] for p in chunk)
            bound_total += self._schedule_batch(chunk, nodes, pods)

    def _schedule_batch(self, chunk: list[dict], nodes: list[dict], pods: list[dict]) -> int:
        self.batches += 1
        t0 = time.monotonic()
        full = cluster_from_api(chunk, nodes, pods)
        # A pod that fits on no node even alone would make every joint
        # assignment infeasible and push the whole batch onto the fallback.
        # Leave such pods Pending and let the policy place the rest.
        placeable = [i for i in range(len(full.pods)) if _fits_alone(full, i)]
        cluster = ClusterBatch(pods=tuple(full.pods[i] for i in placeable), nodes=full.nodes)
        assignment = [UNASSIGNED] * len(full.pods)
        source = "none"
        if cluster.pods:
            if self.policy.fits(cluster):
                res = self.policy.schedule(cluster, attempts=self.attempts)
                sub, source = res.assignment, res.source
            else:  # more nodes than the network was trained for
                from schedgym.baselines import best_fit_decreasing

                sub, source = best_fit_decreasing(cluster), "best_fit_decreasing(too_many_nodes)"
            for i, a in zip(placeable, sub):
                assignment[i] = a
        check = validate_assignment(full, assignment)
        latency_ms = (time.monotonic() - t0) * 1000

        decisions = {}
        bound = 0
        for pod, node_idx in zip(chunk, assignment):
            if node_idx == UNASSIGNED:
                decisions[pod_key(pod)] = None
                self._mark_unschedulable(pod, len(nodes))
                continue
            node_name = full.nodes[node_idx].name
            decisions[pod_key(pod)] = node_name
            if self._bind(pod, node_name, source):
                bound += 1
                self.backoff.forget(pod["metadata"]["uid"])
        log.info(
            json.dumps(
                {
                    "msg": "batch",
                    "batch": self.batches,
                    "source": source,
                    "pods": len(chunk),
                    "nodes": len(nodes),
                    "bound": bound,
                    "feasible": check.is_feasible,
                    "active_nodes": check.active_node_count,
                    "packing_density": round(check.packing_density, 4),
                    "latency_ms": round(latency_ms, 1),
                    "assignments": decisions,
                }
            )
        )
        return bound

    # -------------------------------------------------------------- writes

    def _bind(self, pod: dict, node_name: str, source: str) -> bool:
        from kubernetes import client
        from kubernetes.client.rest import ApiException

        md = pod["metadata"]
        body = client.V1Binding(
            metadata=client.V1ObjectMeta(name=md["name"], namespace=md["namespace"], uid=md["uid"]),
            target=client.V1ObjectReference(api_version="v1", kind="Node", name=node_name),
        )
        try:
            # _preload_content=False: the generated client fails to deserialize
            # the Status object the Binding subresource returns.
            self.core.create_namespaced_pod_binding(md["name"], md["namespace"], body, _preload_content=False)
        except ApiException as exc:
            log.warning("bind %s -> %s failed: %s %s", pod_key(pod), node_name, exc.status, exc.reason)
            self.backoff.failed(md["uid"])
            return False
        self._event(pod, "Normal", "Scheduled", "Binding",
                     f"Successfully assigned {pod_key(pod)} to {node_name} (rl-scheduler, {source}, batch {self.batches})")
        return True

    def _mark_unschedulable(self, pod: dict, num_nodes: int) -> None:
        from kubernetes.client.rest import ApiException

        md = pod["metadata"]
        msg = f"0/{num_nodes} nodes are available: rl-scheduler found no feasible placement in batch {self.batches}"
        self.backoff.failed(md["uid"])
        patch = {
            "status": {
                "conditions": [
                    {
                        "type": "PodScheduled",
                        "status": "False",
                        "reason": "Unschedulable",
                        "message": msg,
                        "lastTransitionTime": _now().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                ]
            }
        }
        try:
            self.core.patch_namespaced_pod_status(md["name"], md["namespace"], patch)
        except ApiException as exc:
            log.warning("status patch for %s failed: %s", pod_key(pod), exc.status)
        self._event(pod, "Warning", "FailedScheduling", "Scheduling", msg)

    def _event(self, pod: dict, type_: str, reason: str, action: str, note: str) -> None:
        from kubernetes import client
        from kubernetes.client.rest import ApiException

        md = pod["metadata"]
        event = client.EventsV1Event(
            # Named like client-go's events: <object>.<hex unix nanos>. (A
            # generateName ending in "." is rejected since Kubernetes 1.37.)
            metadata=client.V1ObjectMeta(name=f"{md['name']}.{time.time_ns():x}", namespace=md["namespace"]),
            event_time=_now(),
            reporting_controller="rl-scheduler",
            reporting_instance=self.identity,
            action=action,
            reason=reason,
            type=type_,
            note=note[:1024],
            regarding=client.V1ObjectReference(
                api_version="v1", kind="Pod", name=md["name"], namespace=md["namespace"], uid=md["uid"]
            ),
        )
        try:
            self.events.create_namespaced_event(md["namespace"], event)
        except ApiException as exc:
            log.warning("event for %s failed: %s", pod_key(pod), exc.status)

    # ----------------------------------------------------------------- run

    def run(self) -> None:
        threading.Thread(target=self._watch_pods, daemon=True, name="pod-watch").start()
        log.info(json.dumps({"msg": "started", "scheduler_names": self.scheduler_names}))
        while True:
            try:
                self.schedule_once()
            except Exception:
                log.exception("scheduling pass failed")
                time.sleep(1.0)
            self._wait_for_batch()


def _load_kube_config(kubeconfig: str | None):
    from kubernetes import client, config

    if kubeconfig:
        config.load_kube_config(config_file=kubeconfig)
    else:
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
    return client.ApiClient()


def _warm_up(policy) -> None:
    """Compile the policy before serving, so the first batch is not slow."""
    from schedgym.generator import generate_dataset

    t0 = time.monotonic()
    policy.schedule(generate_dataset(1, seed=0)[0])
    log.info(json.dumps({"msg": "policy compiled", "seconds": round(time.monotonic() - t0, 1)}))


def main(argv=None) -> None:
    from schedgym.schedule import PolicyScheduler
    from schedgym.train import load_checkpoint

    parser = argparse.ArgumentParser(description="Kubernetes scheduler backed by the trained RL policy")
    parser.add_argument("--checkpoint", default=os.environ.get("RL_SCHEDULER_CHECKPOINT", DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--scheduler-name", action="append", dest="scheduler_names",
        help="spec.schedulerName to serve (repeatable; default rl-scheduler)",
    )
    parser.add_argument("--samples", type=int, default=512, help="best-of-K samples (1 = argmax only)")
    parser.add_argument("--attempts", type=int, default=3,
                        help="best-of-K rounds before falling back to best_fit_decreasing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-window", type=float, default=1.0, help="seconds of quiet that end a pod burst")
    parser.add_argument("--max-batch-wait", type=float, default=5.0, help="max seconds to wait for a burst to end")
    parser.add_argument("--kubeconfig", default=None, help="default: in-cluster config, then ~/.kube/config")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    policy = PolicyScheduler(load_checkpoint(args.checkpoint), samples=args.samples, seed=args.seed)
    _warm_up(policy)
    sched = RLKubeScheduler(
        _load_kube_config(args.kubeconfig),
        policy,
        args.scheduler_names or ["rl-scheduler"],
        batch_window=args.batch_window,
        max_batch_wait=args.max_batch_wait,
        attempts=args.attempts,
    )
    sched.run()


if __name__ == "__main__":
    main()
