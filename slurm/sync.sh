#!/usr/bin/env bash
# LOCAL (Mac).   bash slurm/sync.sh push   -> code to Engaging (never sends results/, env, caches)
#                bash slurm/sync.sh pull   -> Engaging results/ + slurm logs into results/engaging/
set -euo pipefail
cd "$(dirname "$0")/.."
R=engaging:orcd/scratch/thickets            # relative to the remote $HOME
SSH="ssh -o BatchMode=yes"
case "${1:-}" in
  push) rsync -az -e "$SSH" --exclude .venv --exclude .git --exclude .claude --exclude results \
              --exclude __pycache__ --exclude .pytest_cache --exclude .DS_Store --exclude 'slurm-*.out' ./ "$R/" ;;
  pull) mkdir -p results/engaging/slurm_logs
        rsync -az -e "$SSH" "$R/results/" results/engaging/
        rsync -az -e "$SSH" --include 'slurm-*.out' --exclude '*' "$R/" results/engaging/slurm_logs/ ;;
  *) echo "usage: $0 push|pull"; exit 1 ;;
esac
