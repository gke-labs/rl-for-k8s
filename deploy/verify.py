"""End-to-end check of rl-scheduler on a cluster from deploy/kind-up.sh.

Run through deploy/verify.sh (needs the repo venv plus `kubernetes`).

Checks, in order:
1. The scheduler is running. In replace mode, kube-scheduler is gone.
2. A single pod is bound by rl-scheduler (`Scheduled` event reported by
   rl-scheduler), and reaches Running on the node rl-scheduler logged.
3. A 15-pod batch (deploy/testdata/workload.yaml): the 14 placeable pods
   reach Running, too-big-0 stays Pending/Unschedulable. Every binding
   matches the scheduler's decision log, and the placement passes the
   constraint oracle on the live cluster state. The workload's explicit
   expectations also hold (nodeSelector, taint, anti-affinity, host ports,
   spread).
4. Replace mode only: a DaemonSet and restarted CoreDNS pods (normally
   placed by kube-scheduler) are placed by rl-scheduler.
5. Secondary mode only: the same batch is run again with the stock
   default-scheduler, and both placements are printed side by side.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import yaml
from kubernetes import client, config
from kubernetes.client.rest import ApiException

from schedgym.constraints import UNASSIGNED, validate_assignment
from schedgym.k8s.adapter import cluster_from_api, effective_requests, pod_key
from schedgym.yaml_io import parse_quantity

REPO = Path(__file__).resolve().parent.parent
WORKLOAD = REPO / "deploy" / "testdata" / "workload.yaml"
PAUSE = "registry.k8s.io/pause:3.10"
GIB = 1024**3


class Verifier:
    def __init__(self, mode: str, namespace: str, timeout: float):
        self.api = client.ApiClient()
        self.core = client.CoreV1Api(self.api)
        self.apps = client.AppsV1Api(self.api)
        self.mode = mode
        self.ns = namespace
        self.timeout = timeout
        self.failures: list[str] = []
        # In replace mode rl-scheduler serves default-scheduler too, so test
        # pods use the default name. That is the point of replacing.
        self.scheduler_name = "rl-scheduler" if mode == "secondary" else "default-scheduler"

    # ------------------------------------------------------------ helpers

    def check(self, ok: bool, what: str) -> bool:
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
        if not ok:
            self.failures.append(what)
        return ok

    def ser(self, obj):
        return self.api.sanitize_for_serialization(obj)

    def pods(self, ns: str, selector: str | None = None) -> list[dict]:
        return self.ser(self.core.list_namespaced_pod(ns, label_selector=selector)).get("items", [])

    def all_pods(self) -> list[dict]:
        return self.ser(self.core.list_pod_for_all_namespaces()).get("items", [])

    def nodes(self) -> list[dict]:
        return self.ser(self.core.list_node()).get("items", [])

    def scheduler_pod(self) -> dict:
        items = self.pods("kube-system", "component=rl-scheduler")
        if not items:
            sys.exit("no rl-scheduler pod in kube-system; run deploy/kind-up.sh first")
        return items[0]

    def decisions(self) -> dict[str, tuple[str | None, str]]:
        """Latest logged decision per pod: key -> (node or None, source)."""
        sp = self.scheduler_pod()
        text = self.core.read_namespaced_pod_log(sp["metadata"]["name"], "kube-system")
        out = {}
        for line in text.splitlines():
            if '"msg": "batch"' not in line:
                continue
            batch = json.loads(line[line.index("{"):])
            for key, node in batch["assignments"].items():
                out[key] = (node, batch["source"], batch["batch"])
        return out

    def scheduled_by(self, pod: dict) -> str | None:
        """reportingController/component of the pod's `Scheduled` event."""
        md = pod["metadata"]
        events = self.ser(
            self.core.list_namespaced_event(md["namespace"], field_selector=f"involvedObject.uid={md['uid']}")
        ).get("items", [])
        for ev in events:
            if ev.get("reason") == "Scheduled":
                return ev.get("reportingComponent") or (ev.get("source") or {}).get("component")
        return None

    def events_for(self, pod: dict, reason: str) -> list[dict]:
        md = pod["metadata"]
        events = self.ser(
            self.core.list_namespaced_event(md["namespace"], field_selector=f"involvedObject.uid={md['uid']}")
        ).get("items", [])
        return [e for e in events if e.get("reason") == reason]

    def wait(self, what: str, fn, timeout: float | None = None):
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            result = fn()
            if result:
                return result
            if time.monotonic() > deadline:
                print(f"  timed out waiting for {what}")
                return result
            time.sleep(1.0)

    def recreate_namespace(self, ns: str) -> None:
        self.delete_namespace(ns)
        self.core.create_namespace(client.V1Namespace(metadata=client.V1ObjectMeta(name=ns)))
        # pods cannot be created until the default service account exists
        self.wait(f"namespace {ns}", lambda: self.core.list_namespaced_service_account(ns).items, 30)

    def delete_namespace(self, ns: str) -> None:
        try:
            self.core.delete_namespace(ns)
        except ApiException as exc:
            if exc.status != 404:
                raise
            return

        def gone():
            try:
                self.core.read_namespace(ns)
                return False
            except ApiException as exc:
                return exc.status == 404

        self.wait(f"namespace {ns} deletion", gone, 180)

    def create_workload(self, ns: str, scheduler_name: str) -> list[str]:
        names = []
        for doc in yaml.safe_load_all(WORKLOAD.read_text()):
            if not doc:
                continue
            doc["metadata"]["namespace"] = ns
            doc["spec"]["schedulerName"] = scheduler_name
            doc["spec"]["terminationGracePeriodSeconds"] = 0
            self.core.create_namespaced_pod(ns, doc)
            names.append(doc["metadata"]["name"])
        return names

    # ------------------------------------------------------------- checks

    def check_scheduler(self) -> None:
        print("\n== scheduler")
        sp = self.scheduler_pod()
        ready = any(c["type"] == "Ready" and c["status"] == "True" for c in sp["status"].get("conditions", []))
        self.check(ready, f"rl-scheduler pod {sp['metadata']['name']} is Ready on {sp['spec'].get('nodeName')}")
        if self.mode == "replace":
            stock = self.pods("kube-system", "component=kube-scheduler")
            self.check(not stock, "kube-scheduler static pod has been removed")
            self.check(not sp["metadata"].get("ownerReferences") or
                       sp["metadata"]["ownerReferences"][0]["kind"] == "Node",
                       "rl-scheduler runs as a static (mirror) pod")
        else:
            stock = self.pods("kube-system", "component=kube-scheduler")
            self.check(bool(stock), "stock kube-scheduler still runs next to it (secondary mode)")

    def check_single_pod(self) -> None:
        print(f"\n== single pod (schedulerName: {self.scheduler_name})")
        pod = client.V1Pod(
            metadata=client.V1ObjectMeta(name="hello", namespace=self.ns, labels={"app": "hello"}),
            spec=client.V1PodSpec(
                scheduler_name=self.scheduler_name,
                termination_grace_period_seconds=0,
                containers=[
                    client.V1Container(
                        name="c", image=PAUSE,
                        resources=client.V1ResourceRequirements(requests={"cpu": "250m", "memory": "256Mi"}),
                    )
                ],
            ),
        )
        self.core.create_namespaced_pod(self.ns, pod)

        def running():
            p = self.ser(self.core.read_namespaced_pod("hello", self.ns))
            return p if p["status"].get("phase") == "Running" else None

        p = self.wait("hello to be Running", running)
        if not self.check(bool(p), "pod hello is Running"):
            return
        node = p["spec"]["nodeName"]
        by = self.wait("Scheduled event", lambda: self.scheduled_by(p), 20)
        self.check(by == "rl-scheduler", f"bound to {node} by {by!r}")
        logged = self.decisions().get(pod_key(p))
        self.check(bool(logged) and logged[0] == node, f"scheduler log decision {logged} matches binding")

    def batch_state(self, ns: str, names: list[str]):
        pods = {p["metadata"]["name"]: p for p in self.pods(ns) if p["metadata"]["name"] in names}
        return pods

    def run_batch(self, ns: str, scheduler_name: str) -> dict[str, dict] | None:
        names = self.create_workload(ns, scheduler_name)
        placeable = [n for n in names if not n.startswith("too-big")]

        def settled():
            pods = self.batch_state(ns, names)
            running = all(pods.get(n, {}).get("status", {}).get("phase") == "Running" for n in placeable)
            big = pods.get("too-big-0", {})
            unsched = any(
                c.get("type") == "PodScheduled" and c.get("reason") == "Unschedulable"
                for c in big.get("status", {}).get("conditions", []) or []
            )
            return pods if running and unsched else None

        pods = self.wait(f"batch in {ns} to settle", settled)
        if not pods:
            pods = self.batch_state(ns, names)
            for n in names:
                p = pods.get(n, {})
                print(f"    {n:12s} phase={p.get('status', {}).get('phase')} node={p.get('spec', {}).get('nodeName')}")
            self.check(False, f"all {len(placeable)} placeable pods Running and too-big-0 Unschedulable")
            return None
        self.check(True, f"all {len(placeable)} placeable pods Running; too-big-0 Pending (Unschedulable)")
        return pods

    def check_placement(self, pods: dict[str, dict], label: str) -> dict:
        """Oracle + explicit checks on a settled batch. Returns stats."""
        nodes = self.nodes()
        node_by = {n["metadata"]["name"]: n for n in nodes}
        names = sorted(pods)
        batch = [pods[n] for n in names]
        batch_uids = {p["metadata"]["uid"] for p in batch}
        others = [p for p in self.all_pods() if p["metadata"]["uid"] not in batch_uids]
        cluster = cluster_from_api(batch, nodes, others)
        index = {n.name: i for i, n in enumerate(cluster.nodes)}
        assignment = [index.get(p["spec"].get("nodeName"), UNASSIGNED) for p in batch]
        result = validate_assignment(cluster, assignment)
        self.check(result.is_feasible, f"{label}: placement passes the constraint oracle on live cluster state"
                   + ("" if result.is_feasible else f": {[v.detail for v in result.violations]}"))

        where = {n: pods[n]["spec"].get("nodeName") for n in names}
        label_of = lambda n, k: (node_by.get(where[n]) or {}).get("metadata", {}).get("labels", {}).get(k)  # noqa: E731
        self.check(label_of("db-0", "disktype") == "hdd", f"{label}: db-0 on the hdd node ({where['db-0']})")
        self.check(label_of("ml-train-0", "workload") == "ml",
                   f"{label}: ml-train-0 on the tainted ml node ({where['ml-train-0']})")
        self.check(where["cache-0"] != where["cache-1"],
                   f"{label}: cache-0/1 on different nodes ({where['cache-0']}, {where['cache-1']})")
        self.check(where["edge-0"] != where["edge-1"],
                   f"{label}: edge-0/1 (hostPort 18080) on different nodes ({where['edge-0']}, {where['edge-1']})")
        zones = Counter(label_of(n, "topology.kubernetes.io/zone") for n in names if n.startswith("api-"))
        all_zones = {n["metadata"]["labels"].get("topology.kubernetes.io/zone") for n in nodes} - {None}
        counts = {z: zones.get(z, 0) for z in sorted(all_zones)}
        self.check(max(counts.values()) - min(counts.values()) <= 1, f"{label}: api-* zone spread {counts} (maxSkew 1)")
        cp = [n for n in names if "control-plane" in (where[n] or "")]
        self.check(not cp, f"{label}: nothing on the control-plane node")

        # Packing on the untainted workers (what the policy optimizes).
        print(f"  {label}: placement")
        stats = {"nodes": {}}
        for node in sorted({w for w in where.values() if w}):
            alloc = node_by[node]["status"]["allocatable"]
            on_node = [p for p in self.all_pods() if p["spec"].get("nodeName") == node
                       and p["status"].get("phase") not in ("Succeeded", "Failed")]
            cpu = sum(effective_requests(p).get("cpu", 0) for p in on_node)
            mem = sum(effective_requests(p).get("memory", 0) for p in on_node)
            frac_cpu, frac_mem = cpu / parse_quantity(alloc["cpu"]), mem / parse_quantity(alloc["memory"])
            stats["nodes"][node] = (frac_cpu, frac_mem)
            batch_here = [n for n in names if where[n] == node]
            print(f"    {node:24s} cpu {frac_cpu:5.0%}  mem {frac_mem:5.0%}  <- {', '.join(batch_here)}")
        stats["where"] = where
        return stats

    def check_rl_batch(self) -> dict | None:
        print(f"\n== batch of 15 pods (deploy/testdata/workload.yaml, schedulerName: {self.scheduler_name})")
        pods = self.run_batch(self.ns, self.scheduler_name)
        if pods is None:
            return None
        decisions = self.decisions()
        mismatched, not_rl, sources, batches = [], [], set(), set()
        for name, p in pods.items():
            key = pod_key(p)
            logged = decisions.get(key)
            if logged:
                sources.add(logged[1])
                batches.add(logged[2])
            if logged is None or logged[0] != p["spec"].get("nodeName"):
                mismatched.append((name, logged, p["spec"].get("nodeName")))
            if p["spec"].get("nodeName") and self.scheduled_by(p) != "rl-scheduler":
                not_rl.append(name)
        self.check(not not_rl, "every bound pod has a Scheduled event from rl-scheduler"
                   + (f" (not: {not_rl})" if not_rl else ""))
        self.check(not mismatched, "every binding matches rl-scheduler's logged decision"
                   + (f" (mismatch: {mismatched})" if mismatched else ""))
        print(f"  decided in batch(es) {sorted(batches)}, source: {sorted(sources)}")
        self.check("policy" in sources, "placement came from the RL policy (not the best_fit_decreasing fallback)")
        failed = self.events_for(pods["too-big-0"], "FailedScheduling")
        self.check(any(e.get("reportingComponent") == "rl-scheduler" for e in failed),
                   "too-big-0 has a FailedScheduling event from rl-scheduler")
        return self.check_placement(pods, "rl-scheduler")

    def check_daemonset(self) -> None:
        print("\n== DaemonSet (pods pinned per node with nodeAffinity matchFields)")
        ds = {
            "apiVersion": "apps/v1", "kind": "DaemonSet",
            "metadata": {"name": "rl-ds", "namespace": self.ns},
            "spec": {
                "selector": {"matchLabels": {"app": "rl-ds"}},
                "template": {
                    "metadata": {"labels": {"app": "rl-ds"}},
                    "spec": {
                        "terminationGracePeriodSeconds": 0,
                        "containers": [{"name": "c", "image": PAUSE,
                                        "resources": {"requests": {"cpu": "50m", "memory": "32Mi"}}}],
                    },
                },
            },
        }
        self.apps.create_namespaced_daemon_set(self.ns, ds)

        def ready():
            s = self.ser(self.apps.read_namespaced_daemon_set("rl-ds", self.ns)).get("status", {})
            want = s.get("desiredNumberScheduled", 0)
            return s if want and s.get("numberReady") == want else None

        status = self.wait("DaemonSet ready", ready)
        if not self.check(bool(status), "DaemonSet rl-ds is fully Ready"):
            return
        pods = self.pods(self.ns, "app=rl-ds")
        nodes = sorted(p["spec"]["nodeName"] for p in pods)
        self.check(len(set(nodes)) == len(nodes) == status["desiredNumberScheduled"],
                   f"one pod per eligible node: {nodes}")
        by = {self.scheduled_by(p) for p in pods}
        self.check(by == {"rl-scheduler"}, f"DaemonSet pods bound by {by}")

    def check_coredns(self) -> None:
        print("\n== restart CoreDNS (kube-system pods normally placed by kube-scheduler)")
        old = {p["metadata"]["uid"] for p in self.pods("kube-system", "k8s-app=kube-dns")}
        self.core.delete_collection_namespaced_pod("kube-system", label_selector="k8s-app=kube-dns")

        def replaced():
            new = [p for p in self.pods("kube-system", "k8s-app=kube-dns") if p["metadata"]["uid"] not in old]
            ok = new and all(
                any(c["type"] == "Ready" and c["status"] == "True" for c in p["status"].get("conditions", []) or [])
                for p in new
            )
            return new if ok and len(new) >= len(old) else None

        new = self.wait("new CoreDNS pods Ready", replaced)
        if not self.check(bool(new), "CoreDNS pods recreated and Ready"):
            return
        by = {self.scheduled_by(p) for p in new}
        self.check(by == {"rl-scheduler"},
                   f"CoreDNS pods on {[p['spec']['nodeName'] for p in new]} bound by {by}")

    def compare_default(self, rl_stats: dict) -> None:
        print("\n== same batch with the stock default-scheduler (for comparison)")
        # Free the capacity the RL placement is using first.
        self.delete_namespace(self.ns)
        ns = f"{self.ns}-default"
        self.recreate_namespace(ns)
        try:
            pods = self.run_batch(ns, "default-scheduler")
            if pods is None:
                return
            d_stats = self.check_placement(pods, "default-scheduler")
        finally:
            self.delete_namespace(ns)

        def summary(stats):
            untainted = {n: v for n, v in stats["nodes"].items()
                         if n not in {stats["where"]["ml-train-0"]}}
            return len(untainted), sorted(untainted)

        rn, rnodes = summary(rl_stats)
        dn, dnodes = summary(d_stats)
        print(f"  untainted workers used by the batch: rl-scheduler {rn} {rnodes} | default-scheduler {dn} {dnodes}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["secondary", "replace"], default="secondary")
    parser.add_argument("--namespace", default="rl-test")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-compare", action="store_true", help="skip the default-scheduler comparison")
    parser.add_argument("--keep", action="store_true", help="leave the test namespace in place")
    args = parser.parse_args(argv)

    config.load_kube_config()
    v = Verifier(args.mode, args.namespace, args.timeout)
    v.check_scheduler()
    v.recreate_namespace(args.namespace)
    v.check_single_pod()
    rl_stats = v.check_rl_batch()
    if args.mode == "replace":
        v.check_daemonset()
        v.check_coredns()
    if args.mode == "secondary" and not args.no_compare and rl_stats:
        v.compare_default(rl_stats)
    elif not args.keep:
        v.delete_namespace(args.namespace)

    print()
    if v.failures:
        print(f"FAILED: {len(v.failures)} check(s)")
        for f in v.failures:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
