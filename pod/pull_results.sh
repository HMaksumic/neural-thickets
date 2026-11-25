#!/usr/bin/env bash
# LOCAL: mirror the pod's results/ into results/pod/ (never touches local results).
#   bash pod/pull_results.sh root@<ip> <port> [remote_dir] [interval_s]   (interval 0 = once)
set -euo pipefail
POD=$1; PORT=$2; DIR=${3:-thickets}; EVERY=${4:-300}
cd "$(dirname "$0")/.."
mkdir -p results/pod
while true; do
  rsync -az -e "ssh -p $PORT" "$POD:$DIR/results/" results/pod/ && echo "[$(date +%T)] pulled $(find results/pod -name runs.csv -exec wc -l {} + | tail -1)"
  [ "$EVERY" = 0 ] && break; sleep "$EVERY"
done
