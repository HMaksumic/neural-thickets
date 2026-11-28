#!/bin/bash
#SBATCH --job-name=thickets-1b
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --signal=B:TERM@120
# 1b pilot, fp32 (no TF32), matrices-only perturbation (CLAUDE.md §3, decided 2026-11-28).
#   stage "calib": pre-registered calibration on step143000, split A only, seeds 10000-10019,
#                  r in {0.5,1,2,3.5,5,8}%; calibrate.py applies the rule mechanically -> summary.json
#   stage "pilot": steps {16000, 143000}, both sigma modes, seeds 0-49, A+B, with the chosen sigma
# GPU: request H200 at submit time if free (sbatch --gres=gpu:h200:1 ...), else this default (L40S).
# Markers: results/markers/pilot1b_<jobid>.DONE / .FAILED. Resubmitting resumes (calibration reused,
# completed seeds skipped).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

MODEL=EleutherAI/pythia-1b-deduped
CAL=results/calibration_1b
MARK=results/markers; mkdir -p "$MARK"
JOB=$SLURM_JOB_ID; STAGE=startup; PID=
fail() { echo "FAILED job=$JOB stage=$STAGE reason=$1 time=$(date -Is)" | tee "$MARK/pilot1b_$JOB.FAILED"; exit 1; }
trap '[ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null; [ -n "$PID" ] && wait "$PID" 2>/dev/null; fail "SIGTERM (time limit or scancel)"' TERM
bg() { "$@" & PID=$!; wait "$PID"; local rc=$?; PID=; return $rc; }

echo "job $JOB on $(hostname) at $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || fail "nvidia-smi"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" \
  || fail "CUDA not available in torch"

STAGE=calib; echo "=== stage calib start $(date -Is)"
bg python calibrate.py --model $MODEL --step 143000 --rel-grid 0.005 0.01 0.02 0.035 0.05 0.08 \
   --seed-start 10000 --n-seeds 20 --device cuda --dtype float32 --perturb matrices \
   --max-batch-tokens 32768 --shared-batch-tokens 8192 --exact-out --out $CAL || fail "calibrate.py exit $?"
read SA SR < <(python -c "import json; s=json.load(open('$CAL/summary.json')); print(s['chosen_sigma_abs'], s['chosen_sigma_rel'])")
[ "$SA" != "None" ] && [ -n "$SA" ] || fail "pre-registered rule found no eligible sigma (see $CAL/summary.json)"
echo "=== stage calib done $(date -Is): CHOSEN sigma_abs=$SA sigma_rel=$SR"

STAGE=pilot; echo "=== stage pilot start $(date -Is)"
bg python sweep.py --model $MODEL --steps 16000 143000 --modes absolute relative \
   --sigma-abs "$SA" --sigma-rel "$SR" --seed-start 0 --n-seeds 50 --device cuda --dtype float32 \
   --perturb matrices --max-batch-tokens 32768 --shared-batch-tokens 8192 --out results/pilot_1b \
   || fail "sweep.py exit $?"
echo "=== stage pilot done $(date -Is)"
STAGE=done
echo "DONE job=$JOB time=$(date -Is)" | tee "$MARK/pilot1b_$JOB.DONE"
