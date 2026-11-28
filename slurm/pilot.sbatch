#!/bin/bash
#SBATCH --job-name=thickets-pilot
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --signal=B:TERM@120
# Pilot: pythia-410m-deduped, steps {16000, 143000}, both sigma modes, seeds 0-49, A+B.
#   stage "main": pre-registered sigma (r=5%): sigma_abs=1.2056e-3, sigma_rel=0.05
#   stage "r2":   pre-declared sensitivity run (r=2%): sigma_abs=4.8222e-4, sigma_rel=0.02
# Markers: results/markers/pilot_<jobid>.DONE or .FAILED (with stage + reason).
# Both stages are resumable: resubmitting this script skips completed seeds.
# Submit from the repo dir on Engaging:  sbatch slurm/pilot.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

MARK=results/markers; mkdir -p "$MARK"
JOB=$SLURM_JOB_ID; STAGE=startup; PID=
fail() { echo "FAILED job=$JOB stage=$STAGE reason=$1 time=$(date -Is)" | tee "$MARK/pilot_$JOB.FAILED"; exit 1; }
trap '[ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null; [ -n "$PID" ] && wait "$PID" 2>/dev/null; fail "SIGTERM (time limit or scancel)"' TERM

echo "job $JOB on $(hostname) at $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || fail "nvidia-smi"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" \
  || fail "CUDA not available in torch"

COMMON=(--model EleutherAI/pythia-410m-deduped --steps 16000 143000 --modes absolute relative
        --seed-start 0 --n-seeds 50 --device cuda --dtype float16
        --max-batch-tokens 32768 --shared-batch-tokens 8192)
run() {
  STAGE=$1; shift
  echo "=== stage $STAGE start $(date -Is)"
  python sweep.py "${COMMON[@]}" "$@" & PID=$!
  wait "$PID"; rc=$?; PID=
  [ "$rc" -eq 0 ] || fail "sweep.py exit code $rc"
  echo "=== stage $STAGE done $(date -Is)"
}
run main --sigma-abs 0.0012055571 --sigma-rel 0.05 --out results/pilot_410m
run r2   --sigma-abs 0.00048222284 --sigma-rel 0.02 --out results/pilot_410m_r2
STAGE=done
echo "DONE job=$JOB time=$(date -Is)" | tee "$MARK/pilot_$JOB.DONE"
