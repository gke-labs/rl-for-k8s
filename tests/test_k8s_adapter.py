"""Live-API JSON -> ClusterBatch conversion used by the Kubernetes scheduler."""

from schedgym.constraints import validate_assignment
from schedgym.k8s.adapter import cluster_from_api, effective_requests, is_pending_for, pod_spec_from_api
from schedgym.types import LabelSelectorRequirement, SelectorOperator

GIB = 1024**3


def _node(name, cpu="4", mem="8Gi", labels=None, taints=None, unschedulable=False):
    return {
        "metadata": {"name": name, "labels": {"kubernetes.io/hostname": name, **(labels or {})}},
        "spec": {"taints": taints or [], "unschedulable": unschedulable},
        "status": {"allocatable": {"cpu": cpu, "memory": mem, "ephemeral-storage": "100Gi", "pods": "110"}},
    }


def _pod(name, cpu="100m", mem="128Mi", ns="default", node=None, labels=None, scheduler="rl-scheduler", **spec):
    return {
        "metadata": {"name": name, "namespace": ns, "uid": f"uid-{ns}-{name}", "labels": labels or {}},
        "spec": {
            "schedulerName": scheduler,
            "containers": [{"name": "c", "resources": {"requests": {"cpu": cpu, "memory": mem}}}],
            **({"nodeName": node} if node else {}),
            **spec,
        },
        "status": {"phase": "Running" if node else "Pending"},
    }


def test_effective_requests_init_sidecar_and_overhead():
    pod = _pod("p", cpu="500m", mem="1Gi")
    pod["spec"]["initContainers"] = [
        {"name": "sidecar", "restartPolicy": "Always", "resources": {"requests": {"cpu": "250m"}}},
        {"name": "init-big", "resources": {"requests": {"cpu": "2", "memory": "512Mi"}}},
    ]
    pod["spec"]["overhead"] = {"cpu": "100m"}
    req = effective_requests(pod)
    # cpu: max(app 0.5 + sidecar 0.25, sidecar 0.25 + init 2) + overhead 0.1
    assert abs(req["cpu"] - 2.35) < 1e-9
    # memory: max(1Gi + 0, 0 + 512Mi) = 1Gi
    assert req["memory"] == GIB


def test_is_pending_for_filters_by_scheduler_name_binding_and_phase():
    assert is_pending_for(_pod("a"), ["rl-scheduler"])
    assert not is_pending_for(_pod("a"), ["default-scheduler"])
    assert not is_pending_for(_pod("a", node="n1"), ["rl-scheduler"])
    no_name = _pod("a")
    del no_name["spec"]["schedulerName"]
    assert is_pending_for(no_name, ["default-scheduler"])
    done = _pod("a")
    done["status"]["phase"] = "Succeeded"
    assert not is_pending_for(done, ["rl-scheduler"])


def test_daemonset_match_fields_pins_pod_to_its_node():
    nodes = [_node("n1"), _node("n2")]
    pod = _pod(
        "ds-abc",
        affinity={
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {"matchFields": [{"key": "metadata.name", "operator": "In", "values": ["n2"]}]}
                    ]
                }
            }
        },
    )
    cluster = cluster_from_api([pod], nodes, [pod])
    assert not validate_assignment(cluster, [0]).is_feasible
    assert validate_assignment(cluster, [1]).is_feasible
    # input is not mutated
    assert "matchFields" in pod["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]


def test_bound_pods_become_existing_load_and_count_for_anti_affinity():
    nodes = [_node("n1", cpu="1"), _node("n2", cpu="4")]
    bound = _pod("old", cpu="800m", node="n1", labels={"app": "web"})
    finished = _pod("done", cpu="4", node="n2")
    finished["status"]["phase"] = "Succeeded"
    anti = {
        "podAntiAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": [
                {"labelSelector": {"matchLabels": {"app": "web"}}, "topologyKey": "kubernetes.io/hostname"}
            ]
        }
    }
    new = _pod("new", cpu="100m", labels={"app": "web"}, affinity=anti)
    cluster = cluster_from_api([new], nodes, [bound, finished, new])

    assert [p.name for p in cluster.pods] == ["default/new"]
    assert [e.name for e in cluster.nodes[0].existing_pods] == ["default/old"]
    assert cluster.nodes[1].existing_pods == ()  # terminal pods hold no resources
    assert not validate_assignment(cluster, [0]).is_feasible  # shares a host with app=web
    assert validate_assignment(cluster, [1]).is_feasible


def test_taints_tolerations_and_empty_key_exists():
    taint = [{"key": "dedicated", "value": "gpu", "effect": "NoSchedule"}]
    nodes = [_node("n1", taints=taint)]
    plain = _pod("plain")
    tolerate_all = _pod("all", tolerations=[{"operator": "Exists", "key": ""}])
    cluster = cluster_from_api([plain, tolerate_all], nodes, [])
    assert not validate_assignment(cluster, [0, -1]).is_feasible
    assert validate_assignment(cluster, [-1, 0]).is_feasible


def test_pod_spec_resources_and_host_ports():
    pod = _pod("p", cpu="1500m", mem="2Gi")
    pod["spec"]["containers"][0]["ports"] = [{"containerPort": 80, "hostPort": 8080}, {"containerPort": 9}]
    spec = pod_spec_from_api(pod)
    assert spec.name == "default/p"
    assert spec.cpu_request == 1.5
    assert spec.memory_request == 2 * GIB
    assert spec.host_ports == (8080,)


def test_gt_lt_selector_operators():
    gt = LabelSelectorRequirement("gen", SelectorOperator.GT, ("3",))
    lt = LabelSelectorRequirement("gen", SelectorOperator.LT, ("3",))
    assert gt.matches({"gen": "4"}) and not gt.matches({"gen": "3"}) and not gt.matches({"gen": "x"})
    assert lt.matches({"gen": "2"}) and not lt.matches({}) and not lt.matches({"gen": "3"})
