#!/bin/bash
#SBATCH --job-name=thk-sw410
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --signal=B:TERM@120
# Final 410m sweep, one half:  sbatch --dependency=afterok:<calib job> slurm/sweep410.sbatch <seed_start>
# Steps 512..143000 (8), both sigma modes, 50 seeds from <seed_start>, A+B, fp32, matrices-only,
# sigma from the pre-registered calibration. Pristine weights on GPU. Resumable (resubmit to continue).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
START=${1:?usage: sbatch slurm/sweep410.sbatch <seed_start>}
CAL=results/calibration_410m_matrices; MARK=results/markers; mkdir -p "$MARK"
JOB=$SLURM_JOB_ID; STAGE=startup; PID=; TAG=sweep410_s${START}_$JOB
fail() { echo "FAILED job=$JOB seeds=$START+50 stage=$STAGE reason=$1 time=$(date -Is)" | tee "$MARK/$TAG.FAILED"; exit 1; }
trap '[ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null; [ -n "$PID" ] && wait "$PID" 2>/dev/null; fail "SIGTERM (time limit or scancel)"' TERM
echo "job $JOB seeds $START..$((START+49)) on $(hostname) at $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv || fail nvidia-smi
read SA SR < <(python -c "import json; s=json.load(open('$CAL/summary.json')); print(s['chosen_sigma_abs'], s['chosen_sigma_rel'])") || fail "no calibration summary"
[ "$SA" != "None" ] && [ -n "$SA" ] || fail "calibration chose no sigma"
echo "sigma_abs=$SA sigma_rel=$SR"
STAGE=sweep
python sweep.py --model EleutherAI/pythia-410m-deduped --steps 512 1000 2000 4000 8000 16000 32000 143000 \
  --modes absolute relative --sigma-abs "$SA" --sigma-rel "$SR" --seed-start "$START" --n-seeds 50 \
  --device cuda --dtype float32 --perturb matrices --max-batch-tokens 32768 --shared-batch-tokens 8192 \
  --out results/sweep_410m_s$START & PID=$!
wait $PID || fail "sweep.py exit $?"; PID=
echo "DONE job=$JOB seeds=$START..$((START+49)) time=$(date -Is)" | tee "$MARK/$TAG.DONE"
