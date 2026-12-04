"""Live Kubernetes API objects -> schedgym `ClusterBatch`.

Inputs are plain JSON dicts in API (camelCase) form, so the same code
serves the in-cluster scheduler (Python client objects, serialized) and
offline checks (`kubectl get pods,nodes -o json`).

Mapping:
- Each pending pod becomes a `PodSpec` named `<namespace>/<name>`.
- Each node becomes a `NodeSpec`. Allocatable comes from `status.allocatable`,
  and every non-terminal pod already bound to the node becomes an
  `ExistingPod` (its requests count as used capacity; its labels count
  for affinity and spread).
- Pod requests follow kube-scheduler's rule: max(sum of app containers plus
  restartable (sidecar) init containers, largest regular init container),
  plus pod overhead.
- `nodeAffinity` `matchFields` on `metadata.name` (what DaemonSet pods use to
  pin themselves to one node) is rewritten as a `matchExpressions` term on
  the node's `kubernetes.io/hostname` label. The schedgym data model only
  matches labels.

Known gaps, inherited from the data model: label selectors in pod
(anti-)affinity and spread constraints ignore namespaces; volumes/PVCs,
`nodeName` and `maxPods` are not modelled.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Iterable

from schedgym.encoding import HOSTNAME_KEY
from schedgym.types import ClusterBatch, ExistingPod, NodeSpec, PodSpec
from schedgym.yaml_io import node_from_manifest, parse_quantity, pod_from_manifest

TERMINAL_PHASES = ("Succeeded", "Failed")
_RESOURCES = ("cpu", "memory", "nvidia.com/gpu", "ephemeral-storage")


def pod_key(pod: dict) -> str:
    md = pod.get("metadata", {})
    return f"{md.get('namespace', 'default')}/{md['name']}"


def is_terminal(pod: dict) -> bool:
    return pod.get("status", {}).get("phase") in TERMINAL_PHASES


def is_pending_for(pod: dict, scheduler_names: Iterable[str]) -> bool:
    """Unbound, not terminating, and addressed to one of `scheduler_names`."""
    spec = pod.get("spec", {})
    return (
        not spec.get("nodeName")
        and spec.get("schedulerName", "default-scheduler") in set(scheduler_names)
        and not pod.get("metadata", {}).get("deletionTimestamp")
        and not is_terminal(pod)
    )


def _requests(container: dict) -> dict[str, float]:
    reqs = container.get("resources", {}).get("requests", {}) or {}
    return {k: parse_quantity(v) for k, v in reqs.items()}


def effective_requests(pod: dict) -> dict[str, float]:
    """Pod-level resource requests, computed the way kube-scheduler does."""
    spec = pod.get("spec", {})
    app = {r: 0.0 for r in _RESOURCES}
    for c in spec.get("containers", []):
        for r, v in _requests(c).items():
            app[r] = app.get(r, 0.0) + v

    sidecars = {r: 0.0 for r in app}
    init_peak = {r: 0.0 for r in app}
    for c in spec.get("initContainers", []) or []:
        req = _requests(c)
        if c.get("restartPolicy") == "Always":  # sidecar: runs alongside the app
            for r, v in req.items():
                sidecars[r] = sidecars.get(r, 0.0) + v
        else:
            for r, v in req.items():
                init_peak[r] = max(init_peak.get(r, 0.0), sidecars.get(r, 0.0) + v)

    total = {r: max(app.get(r, 0.0) + sidecars.get(r, 0.0), init_peak.get(r, 0.0)) for r in set(app) | set(init_peak)}
    for r, v in (spec.get("overhead") or {}).items():
        total[r] = total.get(r, 0.0) + parse_quantity(v)
    return total


def _host_ports(pod: dict) -> tuple[int, ...]:
    spec = pod.get("spec", {})
    containers = list(spec.get("containers", [])) + list(spec.get("initContainers", []) or [])
    return tuple(p["hostPort"] for c in containers for p in c.get("ports", []) or [] if p.get("hostPort"))


def _rewrite_match_fields(pod: dict, hostname_by_node: dict[str, str]) -> dict:
    """Rewrite `matchFields: metadata.name` node-affinity terms into label
    terms on `kubernetes.io/hostname`. Returns a modified deep copy."""
    affinity = pod.get("spec", {}).get("affinity", {}) or {}
    required = (affinity.get("nodeAffinity") or {}).get("requiredDuringSchedulingIgnoredDuringExecution")
    if not required or not any(t.get("matchFields") for t in required.get("nodeSelectorTerms", [])):
        return pod

    pod = copy.deepcopy(pod)
    terms = pod["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    for term in terms:
        for field in term.pop("matchFields", []) or []:
            if field.get("key") != "metadata.name":
                raise ValueError(f"unsupported nodeAffinity matchFields key {field.get('key')!r}")
            values = [hostname_by_node.get(name, f"<missing-node:{name}>") for name in field.get("values", [])]
            term.setdefault("matchExpressions", []).append(
                {"key": HOSTNAME_KEY, "operator": field["operator"], "values": values}
            )
    return pod


def pod_spec_from_api(pod: dict, hostname_by_node: dict[str, str] | None = None) -> PodSpec:
    doc = _rewrite_match_fields(pod, hostname_by_node or {})
    req = effective_requests(pod)
    spec = pod_from_manifest(doc)
    # An empty toleration key with operator Exists tolerates every taint;
    # the data model spells that `key=None`.
    tolerations = tuple(dataclasses.replace(t, key=None) if t.key == "" else t for t in spec.tolerations)
    return dataclasses.replace(
        spec,
        name=pod_key(pod),
        tolerations=tolerations,
        cpu_request=req.get("cpu", 0.0),
        memory_request=req.get("memory", 0.0),
        gpu_request=int(req.get("nvidia.com/gpu", 0.0)),
        ephemeral_storage_request=req.get("ephemeral-storage", 0.0),
        host_ports=_host_ports(pod),
    )


def existing_pod_from_api(pod: dict) -> ExistingPod:
    req = effective_requests(pod)
    return ExistingPod(
        name=pod_key(pod),
        cpu_request=req.get("cpu", 0.0),
        memory_request=req.get("memory", 0.0),
        gpu_request=int(req.get("nvidia.com/gpu", 0.0)),
        ephemeral_storage_request=req.get("ephemeral-storage", 0.0),
        labels=dict(pod.get("metadata", {}).get("labels", {}) or {}),
        host_ports=_host_ports(pod),
    )


def hostname_map(nodes: list[dict]) -> dict[str, str]:
    return {
        n["metadata"]["name"]: (n["metadata"].get("labels") or {}).get(HOSTNAME_KEY, n["metadata"]["name"])
        for n in nodes
    }


def node_spec_from_api(node: dict, bound_pods: list[dict]) -> NodeSpec:
    spec = node_from_manifest(node)
    existing = tuple(existing_pod_from_api(p) for p in bound_pods if not is_terminal(p))
    return dataclasses.replace(spec, existing_pods=existing)


def cluster_from_api(pending: list[dict], nodes: list[dict], all_pods: list[dict]) -> ClusterBatch:
    """Build the batch to schedule. `all_pods` may include the pending pods
    themselves (they are skipped, since they have no `nodeName`)."""
    by_node: dict[str, list[dict]] = {n["metadata"]["name"]: [] for n in nodes}
    for p in all_pods:
        node_name = p.get("spec", {}).get("nodeName")
        if node_name in by_node:
            by_node[node_name].append(p)
    hostnames = hostname_map(nodes)
    return ClusterBatch(
        pods=tuple(pod_spec_from_api(p, hostnames) for p in pending),
        nodes=tuple(node_spec_from_api(n, by_node[n["metadata"]["name"]]) for n in nodes),
    )
