# Project: Do Neural Thickets Grow During Pretraining?

MIT 6.7960 Deep Learning (Fall 2026), Homework 5 Part B mini-project, **Option 2: Empirical / Engineering track** (20 pts).
Student: Hamza Maksumić.

Paper reference (definitions, numbers, hyperparameters): @docs/neural_thickets_paper.md

---

## 1. Assignment constraints (from the HW5 handout)

- **Track:** Option 2. Pick a problem, apply a technique from class, investigate a specific question, evaluate, reflect. Must go beyond reimplementing an existing model. Start from a question whose answer isn't already known.
- **Time budget: ~10 hours total.** About 2–3 h choosing the direction and central claim, 5–7 h on experiments and results, 1–2 h on the writeup. If something is blowing past this, scale down rather than expand.
- **AI use:** allowed and encouraged for code and experiments. **The writeup must NOT be written with AI.**
- **Submission:**
  1. A shareable Google Drive link to an **HTML file or Colab notebook** the staff can open and interact with.
  2. A short writeup (can be a blog post) answering: **(a) Problem**: what and why it matters. **(b) Approach**: technique from class and why it should work. **(c) Results and challenges**: observations, practical problems and fixes, limitations, lessons.

### Agent rules that follow from this
- **Never draft, outline in prose, or edit the writeup text** (the problem/approach/results paragraphs or the blog post). If asked, decline briefly and offer what is allowed instead: figures, tables, numbers, sanity checks of claims against the data, or bullet lists of *results* (not prose).
- Notebook markdown cells are fine for **technical documentation** (how to run, what a cell computes, column meanings). Keep them factual and short, and don't let them turn into the report.
- Keep scope tight. Don't add tasks, models or analyses beyond §3 without the student agreeing.

## 2. Research question

**At a fixed model size, does the density of task-improving weight perturbations (the "thicket") increase over the course of pretraining? Is the change gradual or a sharp transition, and does it survive controlling for weight-norm growth?**

Why it's open: the paper shows density rising with *model size* (Qwen2.5 0.5B–32B), but size is confounded with data and recipe. Its §11 explicitly asks *when and why* pretraining enters the thicket regime. Pythia publishes intermediate checkpoints of the same models trained on the same data in the same order, which isolates pretraining duration.

### Hypotheses / possible outcomes (all are reportable)
- H1 gradual: δ(m) rises smoothly with training step.
- H2 transition: δ(m) is near zero, then jumps over a narrow range of steps.
- H3 non-monotonic: δ rises, then falls as the base model saturates on the task (the paper's "plateau" regime).
- H4 artifact: the rise under absolute σ disappears under norm-relative σ, i.e. it's driven by weight norms growing during training.

## 3. Experimental design

### Models and checkpoints
- Primary: `EleutherAI/pythia-410m-deduped`. Optional second size: `pythia-160m-deduped` (cheaper) or `pythia-1b-deduped` (if compute allows).
- Load with `revision="stepN"`. Pythia has 154 checkpoints: `step0`, log-spaced `step1 … step512`, then every 1000 steps up to `step143000` (final).
- **Final sweep (decided 2026-11-28): `pythia-410m-deduped` at steps 512, 1000, 2000, 4000, 8000, 16000, 32000, 143000**, both σ modes, N = 100 seeds (0–99, run as two parallel jobs 0–49 / 50–99 and merged), A+B, fp32, matrices-only. The 1b pilot (steps 16000/143000, r = 16%, N = 50) is kept as a scale check. The 410m all-parameters fp16 pilot is kept only to document why matrices-only was adopted.
- Debug everything on `pythia-70m-deduped` first (CPU or a cheap GPU).

### Tasks (multiple choice, scored by log-likelihood; no generation)
- ARC-Easy, PIQA, SciQ (three tasks, so spectral discordance can be computed).
- **Datasets (verified, pinned in `src/data.py`):** ARC-Easy = `allenai/ai2_arc` config `ARC-Easy`, test split, 4-choice items only (2365/2376). PIQA = `baber/piqa` (parquet mirror; original `ybisk/piqa` needs a loading script, which `datasets` ≥4 refuses), validation split (test labels hidden). SciQ = `allenai/sciq`, test split.
- Prompt format (lm-eval-harness style, **frozen**): `Question: {q}\nAnswer:` + `" {choice}"` for ARC-Easy and PIQA. SciQ: `{support}\nQuestion: {q}\nAnswer:` + `" {choice}"` (support passage kept; choice order shuffled per item with a fixed seed). Choices never appear in the prompt; each is only scored as a continuation. Never tune templates on held-out data.
- **Scoring (frozen 2026-11-24):** primary = **char-normalized** (sum of continuation log-probs / continuation length in characters, i.e. lm-eval `acc_norm`). Robustness check = **sum** of continuation log-probs (lm-eval `acc`). `PRIMARY_SCORE` in `src/score.py`; recorded in every run's config.
- **Base-accuracy check first:** for every planned checkpoint, compute base accuracy on all tasks. Checkpoints at chance level are still informative (needle regime) but noisy, so note this. If 410M is near chance everywhere except the final checkpoint, consider 1B.

### Data splits
- Per task, sample a fixed **800 examples** with a fixed seed (`SAMPLE_SEED = 0`). **Split A (selection) = first 200**, matching the paper's 200-sample D_train. **Split B (held-out) = remaining 600**. Non-overlapping. (Resampled 2026-11-24 from 200/200; same permutation, so A is unchanged.)
- Same examples for every checkpoint and every perturbation.

### Perturbations
- θ' = θ + σ · ε(seed), with ε ~ N(0, I) drawn independently per parameter tensor.
- **Use the same N seeds at every checkpoint** (common random numbers). Parameter shapes are identical across a model's checkpoints, so the noise direction is the same and comparisons across steps are paired.
- N ≈ 100–150 seeds per (checkpoint, σ condition). Increase only if time allows.
- **Two σ conditions** (the key control):
  1. **absolute**: per-parameter std σ_abs, as in the paper (§2 used 0.005, RandOpt used {1,2,3}e-3).
  2. **relative**: per-tensor std = σ_rel × RMS(θ_tensor) computed at that checkpoint.
- **σ calibration: PRE-REGISTERED 2026-11-24, before any calibration run** (`calibrate.py`):
  - Setting: `pythia-410m-deduped` step143000, absolute mode, **split A only (never touch B)**, primary score (char-normalized). 20 calibration seeds **10000–10019**, disjoint from sweep seeds (0…N−1), so the sweep population is never used for selection.
  - Units: mean relative noise r(σ_abs) = Σ_t n_t·(σ_abs / RMS_t) / Σ_t n_t over all perturbed tensors t (n_t = element count, RMS_t at step143000). Measured: Σ_t n_t/RMS_t / Σ_t n_t = 41.47, so r = 41.47·σ_abs. (For reference, σ_abs / param-weighted-mean RMS = 36.0·σ_abs.)
  - Grid: r ∈ {0.5, 1, 2, 3.5, 5}% → σ_abs ≈ {1.21e-4, 2.41e-4, 4.82e-4, 8.44e-4, 1.21e-3}.
  - Statistic: for each σ and task, med_t = median over the 20 seeds of (acc_A(seed) − base_A) in points. avg = mean of med_t over the 3 tasks.
  - **Eligible σ:** −5 ≤ avg ≤ −1, AND for every task, base_A + med_t > chance_t + 1 binomial SE at chance with n=200 (i.e. > 28.06% for ARC-E/SciQ, > 53.54% for PIQA).
  - **Choice:** one σ_abs shared across tasks. If several are eligible, take the one with avg closest to −3. If none: (a) if every grid value has avg > −1, extend upward ×2 (r = 10%, 20%, …), stopping at σ_abs = 0.005 (the paper's density σ); (b) if avg jumps from > −1 to < −5 between adjacent values, insert their geometric mean. At most 2 extra σ values; if still none, stop and report.
  - **σ_rel** = r(σ_abs) = σ_abs · Σ_t n_t/RMS_t(143000) / Σ_t n_t, i.e. per-tensor std σ_rel·RMS_t gives the same parameter-count-weighted mean relative noise at step143000 as σ_abs.
  - Report per-σ histograms of (acc_A − base_A) per task and the number of seeds beating base on A (descriptive only, never used for selection beyond the rule above).
  - **Outcome (2026-11-25, `results/calibration/20261125-112633/`, MPS fp32):** base A = 45.0 / 65.0 / 74.0 (ARC-E / PIQA / SciQ). avg of median gains by r: 0.5% −0.33, 1% −0.25, 2% −0.50, 3.5% −1.67 (eligible), 5% −2.00 (eligible). Rule picks the eligible σ closest to −3 → **σ_abs = 1.2056e-3 (r = 5%), σ_rel = 0.05**. No extension was triggered. Note: this is the top of the grid, and per-task medians at r=5% diverge (ARC −3.25, PIQA +1.25, SciQ −4.00).
- **Pre-declared sensitivity run (written 2026-11-28, before the pilot ran):** the pilot is repeated with identical settings (same checkpoints, modes, seeds 0–49, A+B) at **r = 2%** (σ_abs = 4.8222e-4, σ_rel = 0.02), output `results/pilot_410m_r2`. It is a robustness check of the r = 5% conclusions only. The pre-registered σ (r = 5%) stays the primary condition.
- **1b calibration: PRE-REGISTERED 2026-11-28, before it ran:** `pythia-1b-deduped` step143000, absolute mode, split A only, primary score, calibration seeds 10000–10019, **matrices-only**, fp32 (no TF32). Grid r ∈ {0.5, 1, 2, 3.5, 5, 8}% of mean relative noise, with r computed over the perturbed matrices at 1b step143000 (factor logged at run time). **Same rule as above:** eligible iff −5 ≤ avg ≤ −1 and no task's median at or below chance + 1 SE; choose the eligible σ with avg closest to −3; same fallback (×2 upward to σ_abs = 0.005, or geometric mean between bracketing values; max 2 extra values; else stop). σ_rel = r(σ_abs). Applied mechanically by `calibrate.py` inside the job, and the pilot uses its output directly.
- **410m matrices-only recalibration: PRE-REGISTERED 2026-11-28, before it ran:** `pythia-410m-deduped` step143000, absolute mode, split A only, primary score, seeds 10000–10019, matrices-only, fp32 (no TF32). Grid r ∈ {0.5, 1, 2, 3.5, 5, 8, 16}%. Same rule (eligible iff −5 ≤ avg ≤ −1 and no task at chance + 1 SE; choose closest to −3). If none is eligible, **at most one** extension value under the original fallback (×2 upward capped at σ_abs = 0.005, or geometric mean between bracketing values), logged in `summary.json`; else stop. σ_rel = r(σ_abs) over the perturbed matrices at step143000. The full sweep uses the chosen σ directly.
- **Perturbed parameters (decided 2026-11-28): weight matrices only, in BOTH σ modes.** Every ≥2-D parameter (attention QKV/dense, MLP weights, embed_in, embed_out); **LayerNorm gains and all biases are excluded** (`PERTURB_SETS["matrices"]` in `src/perturb.py`, tested in `tests/test_perturb_matrices.py`). **Deviation from the paper**, which perturbs all parameters. Reason: in the 410m pilot (all parameters), relative mode gave LayerNorm gains/biases (RMS up to ~3.5 / 7.8) about 40–140× the noise they get in absolute mode, so relative σ was far more destructive than absolute at matched mean relative noise (SciQ median −14.5 vs −3.5 pts at step143000), which confounds the H4 control. Noise per matrix is unchanged (same global param index). The 410m pilot and 410m calibration (all parameters, fp16) are superseded: 410m must be recalibrated under matrices-only before any 410m sweep.

### Metrics (per model × checkpoint × task × σ condition)
- `base_acc` on A and B.
- Per seed: acc on A and B.
- **δ(m)** on split A for m ∈ {0, +1, +2} accuracy points (absolute points, not % of base. Optionally also report the paper-style relative thresholds).
- **Held-out survival:** among seeds with acc_A ≥ base_A + m, the fraction with acc_B ≥ base_B + m. Also report corr(acc_A − base_A, acc_B − base_B) across seeds.
- **Chance-level caveat (important):** near chance or at a noisy base, perturbations move accuracy up or down roughly at random. Raw δ(m≈0) can then be ~50% with **no real thicket**. Also, δ uses ≥, so ties inflate δ(0). Always report the tie rate and strict-improvement δ, and treat **held-out survival and the A/B gain correlation as the primary evidence** that improvements are real. Raw δ alone is never enough to claim a thicket.
- **Noise floor:** binomial SE at n=200 (≈ ±3.5 pts at p=0.5) for split A, n=600 (≈ ±2.0 pts) for split B. Also an empirical floor: the spread of base accuracy over random 200/600 resplits of the 800 examples.
- **Spectral discordance D** across the 3 tasks (percentile ranks of split-A accuracy across seeds, Pearson correlations, D = 1 − mean off-diagonal correlation).
- **Mini-RandOpt:** take the top-K seeds by split-A accuracy (K ∈ {1, 5, 10}). Majority vote over their argmax choices on split B (break ties by summed log-prob across the voters). Compare to base on split B.
- **Prediction flip rate vs base (EXPLORATORY, added 2026-11-28, not pre-registered):** fraction of items whose predicted choice differs from the base model's, regardless of correctness (`metrics.flip_rate`). Describes how much a perturbation changes behaviour. It also defines the numerical-precision floor (fp16 vs fp32 base flips).

### Main figures (target)
1. δ(m=0) and δ(m=+1) vs training step (log x-axis), one line per task, with absolute and relative σ side by side.
2. Held-out survival vs step.
3. Spectral discordance vs step.
4. Mini-RandOpt held-out gain over base vs step.
5. Appendix: histograms of (acc − base) per checkpoint, like the paper's Fig. 12.

## 4. Compute plan

- **Platform (since 2026-11-28): MIT ORCD Engaging, SLURM.** SSH alias `engaging` (ControlMaster; always use `ssh -o BatchMode=yes`; if it ever asks for a password or Duo, stop and tell the student).
- Partition `mit_normal_gpu`: 6 h max wall time; QoS limit 2 GPUs / 32 CPUs / 515 GB per user. GPU types: L40S (48 GB, ~50 nodes), H200 (141 GB), B200, one H100 node. No node features to OR GPU types, so jobs request `--gres=gpu:l40s:1`. Compute nodes have internet, but jobs run with `HF_HUB_OFFLINE=1` from a cache prefetched on the login node.
- **Storage:** everything under `/home/$USER/orcd/scratch/thickets` (code, `env/` conda env with python 3.11 + `requirements.txt`, `hf/` = `HF_HOME`, `results/`). The personal pool is not provisioned; scratch quota is 1 TB and **not backed up**, so results are always pulled to the Mac (`results/engaging/`). Home (200 GB) is not used for caches.
- Workflow: `bash slurm/sync.sh push` (code) → `sbatch slurm/<job>.sbatch` on Engaging → job writes `results/markers/<name>_<jobid>.DONE|FAILED` → `bash slurm/sync.sh pull`. One-time env: `bash slurm/setup_env.sh` on the login node. `sweep.py` appends results after every seed and resumes at seed granularity, so a timed-out job is simply resubmitted.
- Rough budget: 2–4 GPU-hours for the full sweep. **Ask before starting any run expected to take more than ~30 minutes or that changes the planned grid.**
- **Analysis and submission:** a Colab notebook (`analysis.ipynb`) that loads the CSVs and makes every figure. It must run on CPU with no GPU, so staff can rerun it.
- Tinker isn't suitable (LoRA-only API, no direct weight access, no Pythia checkpoints).

## 5. Implementation notes

- **Precision (decided 2026-11-28): fp32 everywhere, TF32 disabled** (`runner.strict_fp32`). Reason: in the 410m pilot, fp16 flipped 0.4–1.9% of base predictions vs fp32 at step143000 (0% at step16000), about ¼ of the r = 2% perturbation flip rate there. Load the model on GPU. Keep a **pristine copy of the original weights** (GPU, if memory allows, else CPU pinned). For each seed: `p.copy_(orig + scale * noise)`. **Never add and subtract noise in place in fp16/bf16** (rounding drift accumulates across seeds).
- Generate noise deterministically: one `torch.Generator` per (seed, parameter index), e.g. seeded with `seed * 100003 + param_idx`. Generate in fp32, then cast. This keeps runs reproducible and the same noise reusable across checkpoints.
- **Do not copy the released RandOpt perturbation code as-is.** Per Asilis et al. (2026), it resets the RNG before each tensor, so same-shaped tensors receive *identical* noise, and its subtractive bf16 restoration leaves artifacts. Our per-(seed, param_idx) generator and restore-from-copy avoid both problems. Keep it that way, and add a unit test that two same-shaped tensors get different noise.
- Pythia's learning rate decays over the run (cosine). Late checkpoints are therefore partly "cooled down", and per the Aleph Alpha blog, cooldown checkpoints can have *lower* density. Duration and LR decay are confounded in Pythia. Note this when interpreting late-training trends; don't try to fix it.
- Batch the scoring: concatenate context + choice, pad, run one forward pass, and gather continuation-token log-probs with an attention mask. Pre-tokenize all examples once per model (the tokenizer is shared across checkpoints).
- Use `torch.inference_mode()`. Free the old model before loading the next checkpoint (`del model; torch.cuda.empty_cache()`).
- **Sweep loop order (decided 2026-11-24): seeds outer, checkpoints inner.** Load every checkpoint's pristine weights once (fp16, on GPU) into one model skeleton's shape. Per seed: generate that seed's noise once on CPU (fp32, per-(seed, param_idx) generator; CPU generation is kept so noise is device-independent), then for each checkpoint set `p = pristine_ckpt + scale * noise` and evaluate. Absolute σ: same scale everywhere. Relative σ: scale per tensor = σ_rel × RMS(that checkpoint's tensor). Resumable at seed granularity: a seed counts as done only when rows for all its (checkpoint, σ condition, task) are written. On restart, skip completed seeds.
- Sanity checks before the sweep:
  - Base accuracies of the final checkpoint roughly match published Pythia numbers for the same tasks (allow for template differences).
  - σ = 0 reproduces base accuracy exactly.
  - Re-running a seed gives identical accuracy.
- Log timing per forward pass so the remaining sweep time can be estimated.

## 6. Repo layout

```
thickets-pythia/
  CLAUDE.md
  docs/neural_thickets_paper.md
  src/
    data.py        # dataset loading, fixed 800-example samples, A/B (200/600) splits, prompt templates
    score.py       # batched log-likelihood MC scoring -> per-example chosen index + per-choice scores
    perturb.py     # deterministic noise, absolute/relative σ, apply/restore weights
    metrics.py     # δ(m), survival, discordance, majority vote
  sweep.py         # CLI: --model --steps --tasks --sigma-mode --sigma --n-seeds --out
  calibrate.py     # σ calibration at final checkpoint
  results/         # CSVs (+ per-example predictions as .npz for majority vote)
  analysis.ipynb   # loads results, makes all figures; CPU-only
```

### Results schema
`results/runs.csv`, one row per evaluation:
`model, step, task, sigma_mode, sigma, seed, split, acc, n, score_type, timestamp`
- Base model rows: `seed = -1`, `sigma = 0`.
- Per-example choices for each (model, step, task, sigma_mode, sigma, seed) go in `results/preds/*.npz` (needed for majority voting and resplit analyses).
- Never overwrite existing results. Append, or write to a new file.

## 7. Working conventions

- Python 3.10+, `torch`, `transformers`, `datasets`, `numpy`, `pandas`, `matplotlib`. Avoid heavy extra dependencies.
- Fix all randomness (data sampling seed, perturbation seeds) and record it in the CSV or a `config.json` saved with each run.
- Prefer small, testable functions. Run a 70M smoke test end to end after any change to scoring or perturbation code.
- When reporting results back, give numbers with n and noise floors. Flag any effect smaller than the noise floor as inconclusive. Don't overstate.