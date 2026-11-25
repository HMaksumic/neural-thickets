# Pilot launch on a Prime Intellect pod (Prime Compute → on-demand pod, one 24 GB+ GPU)

Pilot: pythia-410m-deduped, checkpoints {16000, 143000}, both σ modes, seeds 0–49, A+B.
σ values from `results/calibration/20261125-112633/summary.json` (pre-registered rule, CLAUDE.md §3): σ_abs = 1.2056e-3 (r = 5%), σ_rel = 0.05.

```bash
# 0) LOCAL: from the pod page, note the SSH user@host and port.
POD=root@<ip>; PORT=<port>

# 1) LOCAL: copy the code (no results, no venv)
bash pod/push_code.sh $POD $PORT

# 2) POD: setup inside tmux (so a dropped SSH session doesn't kill anything)
ssh -p $PORT $POD
tmux new -s sweep
cd ~/thickets && bash pod/setup.sh 16000 143000      # venv, pinned deps, prefetch, CPU tests -> "SETUP OK"

# 3) POD (same tmux window): launch the pilot
source .venv/bin/activate && export HF_HOME=$(grep -o 'HF_HOME=.*' ~/.bashrc | tail -1 | cut -d= -f2)
python sweep.py --model EleutherAI/pythia-410m-deduped --steps 16000 143000 \
  --modes absolute relative --sigma-abs 0.0012055571 --sigma-rel 0.05 \
  --seed-start 0 --n-seeds 50 --device cuda --dtype float16 \
  --max-batch-tokens 32768 --shared-batch-tokens 8192 \
  --out results/pilot_410m
# detach: Ctrl-b d      reattach: tmux attach -t sweep      progress: tail -f results/pilot_410m/sweep.log

# 4) LOCAL (separate terminal): mirror results every 5 min into results/pod/
bash pod/pull_results.sh $POD $PORT thickets 300

# 5) Before terminating the pod: final pull, check row counts match, then stop the pod.
bash pod/pull_results.sh $POD $PORT thickets 0
ssh -p $PORT $POD 'wc -l ~/thickets/results/pilot_410m/runs.csv'; wc -l results/pod/pilot_410m/runs.csv
```

Resume after any interruption: rerun the exact same `sweep.py` command (completed seeds are skipped;
a different config is refused). Expected rows: 24 base + 50 seeds × 48 = 2424 lines + header.
First things to look at in the log: `self-checks:` (σ=0 identical, seed re-run identical,
shared-vs-uncached agreement in fp16) and the `base step…` accuracies vs the fp32 base check
(results/base_check/20261124-211514).
