#!/usr/bin/env bash
# Verify rl-scheduler on a cluster created by deploy/kind-up.sh.
#
#   deploy/verify.sh [--mode secondary|replace] [--name NAME] [verify.py args...]
#
# Uses the repo's .venv (needs `pip install -e '.[k8s]'`) and the kubeconfig
# kind-up.sh wrote to .kind/<name>/kubeconfig.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=rl-sched
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --name=*) NAME="${1#*=}"; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
export KUBECONFIG="${KUBECONFIG:-$REPO/.kind/$NAME/kubeconfig}"
PY="${PYTHON:-$REPO/.venv/bin/python}"
[[ -x "$PY" ]] || PY=python3
"$PY" -c 'import kubernetes, schedgym' 2>/dev/null \
  || { echo "install the deps first: $PY -m pip install -e '$REPO[k8s]'" >&2; exit 1; }
exec "$PY" "$REPO/deploy/verify.py" "${ARGS[@]}"
