#!/usr/bin/env bash
# LOCAL: copy the repo (code only) to the pod.   bash pod/push_code.sh root@<ip> <port> [remote_dir]
set -euo pipefail
POD=$1; PORT=$2; DIR=${3:-thickets}
cd "$(dirname "$0")/.."
rsync -az -e "ssh -p $PORT" --exclude .venv --exclude .git --exclude .claude --exclude results \
      --exclude __pycache__ --exclude .pytest_cache --exclude .DS_Store ./ "$POD:$DIR/"
echo "pushed to $POD:$DIR"
