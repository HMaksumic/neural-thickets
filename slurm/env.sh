# Source on Engaging (login node or job):  source slurm/env.sh
# Everything lives on orcd scratch (personal pool not provisioned; $HOME avoided for caches).
export THICKETS_BASE=/home/$USER/orcd/scratch/thickets      # code + results (rsynced from the Mac)
export THICKETS_ENV=$THICKETS_BASE/env                       # conda env (python 3.11 + requirements.txt)
export HF_HOME=$THICKETS_BASE/hf                             # model + dataset cache
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
module load miniforge/26.7.2-0 >/dev/null 2>&1
if [ -x "$THICKETS_ENV/bin/python" ]; then export PATH="$THICKETS_ENV/bin:$PATH"; fi   # (no bare && : must not fail under set -e)
