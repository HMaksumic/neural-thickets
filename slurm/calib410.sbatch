#!/bin/bash
#SBATCH --job-name=thk-cal410
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --signal=B:TERM@120
# Pre-registered 410m matrices-only recalibration (CLAUDE.md §3): step143000, split A only,
# seeds 10000-10019, r in {0.5,1,2,3.5,5,8,16}%, at most one extension. fp32, no TF32.
# Exits non-zero (FAILED marker) if no sigma is eligible, so dependent sweep jobs never start.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
CAL=results/calibration_410m_matrices; MARK=results/markers; mkdir -p "$MARK"
JOB=$SLURM_JOB_ID; STAGE=calib; PID=
fail() { echo "FAILED job=$JOB stage=$STAGE reason=$1 time=$(date -Is)" | tee "$MARK/calib410_$JOB.FAILED"; exit 1; }
trap '[ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null; [ -n "$PID" ] && wait "$PID" 2>/dev/null; fail "SIGTERM (time limit or scancel)"' TERM
echo "job $JOB on $(hostname) at $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv || fail nvidia-smi
python calibrate.py --model EleutherAI/pythia-410m-deduped --step 143000 \
  --rel-grid 0.005 0.01 0.02 0.035 0.05 0.08 0.16 --max-extra 1 \
  --seed-start 10000 --n-seeds 20 --device cuda --dtype float32 --perturb matrices \
  --max-batch-tokens 32768 --shared-batch-tokens 8192 --exact-out --out $CAL & PID=$!
wait $PID || fail "calibrate.py exit $?"; PID=
read SA SR < <(python -c "import json; s=json.load(open('$CAL/summary.json')); print(s['chosen_sigma_abs'], s['chosen_sigma_rel'])")
[ "$SA" != "None" ] && [ -n "$SA" ] || fail "pre-registered rule found no eligible sigma (see $CAL/summary.json)"
echo "DONE job=$JOB CHOSEN sigma_abs=$SA sigma_rel=$SR time=$(date -Is)" | tee "$MARK/calib410_$JOB.DONE"
