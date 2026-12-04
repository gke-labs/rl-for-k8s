#!/usr/bin/env bash
# Create a kind cluster whose pods are scheduled by the RL policy.
#
#   deploy/kind-up.sh [--mode secondary|replace] [--name NAME] [--recreate] [--skip-build]
#
# --mode secondary (default): rl-scheduler runs as a Deployment next to the
#     stock kube-scheduler. Pods opt in with `spec.schedulerName: rl-scheduler`.
# --mode replace: kube-scheduler's static pod is removed from the control
#     plane, and rl-scheduler runs as a static pod in its place, serving
#     `default-scheduler` (every pod) as well as `rl-scheduler`.
#
# Cluster: 1 control plane + 4 workers. kind nodes all see the host's full
# CPU/memory, so each worker reserves the difference (kubelet --kube-reserved)
# to get a mixed set of node sizes for the policy to pack:
#
#   worker   allocatable   labels                                  taint
#   worker   4 CPU  8Gi    zone-a, disktype=ssd
#   worker2  8 CPU 16Gi    zone-b, disktype=ssd
#   worker3  8 CPU 16Gi    zone-c, disktype=hdd
#   worker4 16 CPU 24Gi    zone-a, disktype=ssd, workload=ml        dedicated=ml:NoSchedule
#
# The kubeconfig goes to .kind/<name>/kubeconfig. ~/.kube/config is left
# alone. Then run deploy/verify.sh.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE=secondary
NAME=rl-sched
RECREATE=0
BUILD=1
NODE_IMAGE="${KIND_NODE_IMAGE:-kindest/node:v1.37.0}"
IMAGE="${RL_SCHEDULER_IMAGE:-rl-scheduler:dev}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --mode=*) MODE="${1#*=}"; shift ;;
    --name) NAME="$2"; shift 2 ;;
    --name=*) NAME="${1#*=}"; shift ;;
    --recreate) RECREATE=1; shift ;;
    --skip-build) BUILD=0; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$MODE" == secondary || "$MODE" == replace ]] || { echo "--mode must be secondary or replace" >&2; exit 2; }

WORK="$REPO/.kind/$NAME"
export KUBECONFIG="$WORK/kubeconfig"
CP="$NAME-control-plane"
mkdir -p "$WORK" "$REPO/.kind/bin"
log() { printf '\n==> %s\n' "$*"; }

# ---------------------------------------------------------------- tools
for tool in docker kind; do
  command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 1; }
done

# A kubectl within one minor version of the cluster. Use the one on PATH if
# it is recent enough, otherwise download the matching release to .kind/bin.
K8S_VERSION="${NODE_IMAGE#*:}"; K8S_VERSION="${K8S_VERSION%%@*}"
KUBECTL="$REPO/.kind/bin/kubectl"
want_minor="$(echo "$K8S_VERSION" | cut -d. -f2)"
kubectl_ok() {
  local minor
  minor="$("$1" version --client -o json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["clientVersion"]["minor"].rstrip("+"))' 2>/dev/null)" || return 1
  [[ -n "$minor" ]] && (( minor >= want_minor - 1 && minor <= want_minor + 1 ))
}
if command -v kubectl >/dev/null && kubectl_ok "$(command -v kubectl)"; then
  KUBECTL="$(command -v kubectl)"
elif ! { [[ -x "$KUBECTL" ]] && kubectl_ok "$KUBECTL"; }; then
  log "downloading kubectl $K8S_VERSION to $KUBECTL"
  curl -fsSLo "$KUBECTL" "https://dl.k8s.io/release/$K8S_VERSION/bin/linux/amd64/kubectl"
  chmod +x "$KUBECTL"
fi
k() { "$KUBECTL" "$@"; }

# Five kind nodes need many inotify instances. With the distro default (128),
# containerd's CRI plugin fails inside the node ("failed to create fsnotify
# watcher: too many open files") and kubeadm init times out.
# https://kind.sigs.k8s.io/docs/user/known-issues/#pod-errors-due-to-too-many-open-files
if (( $(sysctl -n fs.inotify.max_user_instances) < 512 || $(sysctl -n fs.inotify.max_user_watches) < 524288 )); then
  cat >&2 <<EOF
inotify limits are too low for a 5-node kind cluster. Raise them with:
  sudo sysctl fs.inotify.max_user_instances=512 fs.inotify.max_user_watches=524288
(persist them in /etc/sysctl.d/ to survive reboots)
EOF
  exit 1
fi

# ------------------------------------------------------------ kind config
HOST_CPUS="$(nproc)"
HOST_MEM_KI="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"

# kube-reserved that leaves <cpu> cores and <gib> GiB allocatable.
reserved() {
  local cpu="$1" gib="$2"
  local rcpu=$(( HOST_CPUS - cpu ))
  local rmem=$(( HOST_MEM_KI - gib * 1024 * 1024 ))
  if (( rcpu < 0 || rmem < 0 )); then
    echo "host has ${HOST_CPUS} CPUs / $((HOST_MEM_KI / 1024 / 1024)) GiB; need at least ${cpu} CPUs / ${gib} GiB" >&2
    exit 1
  fi
  echo "cpu=${rcpu},memory=${rmem}Ki"
}

worker() {  # worker <cpu> <gib> <zone> <disktype> [extra label lines] [taint]
  local cpu="$1" gib="$2" zone="$3" disk="$4" extra_labels="${5:-}" taint="${6:-}"
  cat <<EOF
  - role: worker
    image: $NODE_IMAGE
    labels:
      topology.kubernetes.io/zone: $zone
      disktype: $disk
$extra_labels
    kubeadmConfigPatchesJSON6902:
      - group: kubeadm.k8s.io
        version: v1beta4
        kind: JoinConfiguration
        patch: |
          - op: add
            path: /nodeRegistration/kubeletExtraArgs/-
            value: {name: kube-reserved, value: "$(reserved "$cpu" "$gib")"}
$taint
EOF
}

ML_TAINT='          - op: add
            path: /nodeRegistration/taints
            value: [{key: dedicated, value: ml, effect: NoSchedule}]'

cat > "$WORK/kind-config.yaml" <<EOF
# generated by deploy/kind-up.sh
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: $NAME
nodes:
  - role: control-plane
    image: $NODE_IMAGE
$(worker 4 8 zone-a ssd)
$(worker 8 16 zone-b ssd)
$(worker 8 16 zone-c hdd)
$(worker 16 24 zone-a ssd "      workload: ml" "$ML_TAINT")
EOF

# ---------------------------------------------------------------- cluster
if kind get clusters 2>/dev/null | grep -qx "$NAME"; then
  if (( RECREATE )); then
    log "deleting existing cluster $NAME"
    kind delete cluster --name "$NAME"
  else
    echo "cluster $NAME already exists; pass --recreate to rebuild it" >&2
    exit 1
  fi
fi

if (( BUILD )); then
  log "building $IMAGE"
  docker build -f "$REPO/deploy/Dockerfile" -t "$IMAGE" "$REPO"
fi

log "creating kind cluster $NAME ($NODE_IMAGE)"
kind create cluster --name "$NAME" --config "$WORK/kind-config.yaml" --kubeconfig "$KUBECONFIG" --wait 3m

log "loading $IMAGE into the cluster nodes"
kind load docker-image "$IMAGE" --name "$NAME"

if [[ "$MODE" == secondary ]]; then
  log "deploying rl-scheduler as a second scheduler (Deployment)"
  k apply -f "$REPO/deploy/manifests/rl-scheduler-secondary.yaml"
  k -n kube-system rollout status deployment/rl-scheduler --timeout=5m
else
  log "replacing kube-scheduler with rl-scheduler (static pod on $CP)"
  docker exec "$CP" mv /etc/kubernetes/manifests/kube-scheduler.yaml /etc/kubernetes/kube-scheduler.yaml.disabled
  docker cp "$REPO/deploy/manifests/rl-scheduler-static-pod.yaml" "$CP:/etc/kubernetes/manifests/rl-scheduler.yaml"
  echo "waiting for the kube-scheduler mirror pod to go away and rl-scheduler to start"
  for _ in $(seq 120); do
    if ! k -n kube-system get pod "kube-scheduler-$CP" >/dev/null 2>&1 \
       && k -n kube-system wait --for=condition=Ready "pod/rl-scheduler-$CP" --timeout=2s >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  k -n kube-system wait --for=condition=Ready "pod/rl-scheduler-$CP" --timeout=10s
fi

echo "waiting for the policy to compile"
for _ in $(seq 120); do
  k -n kube-system logs -l component=rl-scheduler --tail=-1 2>/dev/null | grep -q '"msg": "started"' && break
  sleep 2
done
k -n kube-system logs -l component=rl-scheduler --tail=-1 | grep -q '"msg": "started"' \
  || { echo "rl-scheduler did not start" >&2; k -n kube-system logs -l component=rl-scheduler --tail=50 >&2; exit 1; }

log "cluster $NAME is ready (mode: $MODE)"
k get nodes \
  -o custom-columns='NAME:.metadata.name,CPU:.status.allocatable.cpu,MEMORY:.status.allocatable.memory,ZONE:.metadata.labels.topology\.kubernetes\.io/zone,DISK:.metadata.labels.disktype,TAINTS:.spec.taints[*].key'
k -n kube-system get pods -l component=rl-scheduler -o wide
cat <<EOF

  export KUBECONFIG=$KUBECONFIG
  $REPO/deploy/verify.sh --mode $MODE
EOF
