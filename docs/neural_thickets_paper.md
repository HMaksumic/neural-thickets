# Reference: Neural Thickets (Gan & Isola, 2026)

**Citation:** Yulu Gan, Phillip Isola. *Neural Thickets: Diverse Task Experts Are Dense Around Pretrained Weights.* arXiv:2603.12228v1, MIT CSAIL, 12 Mar 2026.
**Project page:** https://thickets.mit.edu  **Code:** https://github.com/sunrainyg/RandOpt

This is a working summary for the project agent. Paraphrased; check the PDF for exact wording, and cite the paper (not this file) in any report.

---

## 1. Core idea

- Standard view: pretraining yields one parameter vector θ, which post-training then refines iteratively (SFT, PPO, GRPO).
- Paper's view: treat the result of pretraining as a **distribution over parameter vectors** (a Gaussian neighborhood around θ). That neighborhood already contains **task-specific experts**.
- **Needle-in-a-haystack regime** (small or untrained models): good solutions take up a negligible fraction of the neighborhood. Finding them needs structured search (gradient descent).
- **Thicket regime** (large, well-pretrained models): task-improving perturbations are **dense**, so random guessing finds them.
- **Plateau regime** (seen in the 1D toy): the base model is already at ceiling on the task, so perturbations can't help.
- Nearby experts are **diverse specialists**, not generalists: a perturbation that helps one task usually hurts others.

## 2. Definitions (use these exactly)

**Solution density.** For score function s(·), base weights θ, and margin m:

    δ(m) = P_{ε ~ N(0, σ² I)} [ s(θ + ε) ≥ s(θ) + m ]

- The paper uses **σ = 0.005** (absolute, isotropic) for the density and landscape figures (§2, App. E).
- Margins are reported as thresholds relative to base, e.g. ≥90%, 95%, 98%, 100%, 103%, 105% of base accuracy (Fig. 3a).
- Note: σ is an **absolute** per-parameter std, not scaled by each layer's weight norm.

**Spectral discordance (solution diversity).** Take N seeds × M tasks. Convert scores to a percentile-rank matrix P ∈ [0,1]^{N×M} (rank of each seed within the population, separately per task). Let C be the M×M Pearson correlation matrix of P's columns.

    D = 1 − (1 / (M(M−1))) · Σ_{j≠k} C_jk

- D → 0: parallel rankings (generalists). D → 1: orthogonal rankings (specialists). Upper bound M/(M−1) at maximal anti-correlation (App. H).
- In the paper, measured with **500 perturbations × 7 tasks** (Countdown, GSM8K, MATH-500, OlympiadBench, MBPP, ROCStories, USPTO).

## 3. Main empirical findings

1. **Density scales with model size** (Qwen2.5-Instruct 0.5B → 32B; Fig. 3a). The share of perturbations at or above base accuracy (Fig. 12, 500 perturbations):
   - GSM8K: 0.5B 0%, 1.5B 18%, 3B 37%, 32B 64%
   - Countdown: 0.5B 8%, 1.5B 48%, 3B 54%, 32B 60%
2. **Diversity scales with model size**: D rises monotonically with scale (Fig. 3b, roughly 0.4 → 1.2 axis range).
3. **Specialists**: per-seed performance profiles across tasks are "spiky" (Fig. 4 left). PCA + K-means on 7-D performance vectors give distinct expert clusters (Fig. 4 right).
4. **Accuracy landscapes** (Fig. 2): 1000 perturbations of Qwen2.5 0.5B–32B, projected to 2D. Small models sit on local maxima. Large models sit in an accuracy "valley" with higher-accuracy peaks around them.
5. **Random guessing is a competitive post-training method** for current models (RandOpt, below).
6. **Ensembling is crucial**: K=50 beats K=1 by a wide margin on most tasks (Fig. 11), though K=1 already beats base.

## 4. Minimal setting: 1D signals (§3, App. F)

- Pretraining data: a mixture of random 1D function families (sinusoidal, linear, harmonic, sigmoidal, sawtooth, square), each with random parameters (phase, amplitude, slope, ...).
- Model: an MLP next-value predictor f_θ: y_ctx → y_next (context window → next value), rolled out autoregressively.
- Probe: N = 1000 perturbations, σ = 0.002, test on a linear signal.
- Three settings, three regimes:
  - no pretraining (Xavier or Kaiming init) → needle in haystack (even large σ doesn't give good continuations)
  - pretraining on mixed signal types → thicket
  - pretraining only on linear signals → plateau (already at ceiling)
- Authors' takeaway: what seems critical is **pretraining on a variety of signal types**. Too little pretraining leaves no solutions nearby. Pretraining on a single type leaves no functional diversity.
- Mean ensembling works for this continuous output.

## 5. RandOpt algorithm (§4, Alg. 1)

    θ_i = θ + σ_i · ε(s_i),   ε ~ N(0, I),   σ_i drawn from a set Σ
    Training:  evaluate all N perturbed models on D_train → keep top-K by score
    Inference: ŷ = mode{ argmax_y f_{θ_i}(y|x) : i ∈ top-K }   (majority vote)

- Fully parallel, no gradients, one synchronization step (selection). O(1) sequential steps vs O(T) for PPO/GRPO/ES.
- Inference cost is K× (K forward passes / generations).
- The noise is fully determined by the seed, so a perturbed model can be stored as (seed, σ).

**Hyperparameters (App. E, Table 3):**
- N = 5000, K = 50, σ ∈ {1, 2, 3}·10⁻³ for the main RandOpt results; σ = 0.005 for the §2 density analysis.
- D_train = the **first 200 training samples** of each dataset. Evaluation uses the full test set (MATH-500 split manually: 200 train / rest test).
- bf16 precision, max sequence length 1024. Hardware: NVIDIA GH200.
- Baselines matched on total training FLOPs: GRPO (B=1024, G=8, 200 iters, lr 1e-6, KL 0.001), PPO (B=128, 600 iters), ES (population 30 × 167 steps, σ=0.001, α=5e-4).
- FLOPs: forward ≈ 2PL, backward ≈ 4PL. RandOpt / ES = 2·T·N·D·PL.
- **Which parameters get perturbed (all vs a subset) isn't spelled out in the paper**. Check the RandOpt repo.

## 6. Post-training results (§5, Table 4)

- Models: Qwen2.5-{0.5B,1.5B,3B}-Instruct, OLMo3-7B (base + instruct), Llama3.1-8B-Instruct.
- Tasks: Countdown, GSM8K, MATH-500, OlympiadBench, MBPP, ROCStories, USPTO.
- RandOpt (K=50) mostly matches or beats PPO, GRPO and ES at equal training FLOPs. Selected numbers:
  - Qwen2.5-1.5B-Inst: GSM8K base 58.8 → RandOpt 76.4 (GRPO 72.1). Countdown 6.7 → 52.7 (GRPO 27.5).
  - Qwen2.5-3B-Inst: GSM8K 79.8 → 87.1 (GRPO 83.2). MATH-500 58.6 → 68.7.
  - OLMo3-7B-Inst: Countdown 64.8 → 85.0.
- Wall-clock demo: OLMo-3-7B-Instruct on Countdown, 200 GH200s, N=2000, K=50 → 70% in 3.2 minutes.
- VLM: Qwen2.5-VL-3B-Instruct on GQA. Perturbing only the language model (frozen vision encoder), N=5000, K=50: 56.6 → 69.0.
- Ensembling helps baselines too (50-pass test-time majority vote). The gap between methods shrinks once all of them are ensembled.

## 7. Scaling properties of RandOpt (§6, Figs. 7, 8, 10, 13)

- At a low enough selection ratio K/N, accuracy rises **monotonically and log-linearly with N**.
- The optimal K/N falls as N grows. Practical rule: keep K small and make N as large as the budget allows.
- **Model scale**: RandOpt fails on GPT-2 (0.1B), gives small gains on Qwen 0.5B, and **kicks in sharply around 1.5B**. Relative gains shrink at larger scale as base accuracy catches up. "RandOpt from scratch" (no pretraining) stays near zero at all scales.
- Scaling PPO/GRPO batch or group size for a single step doesn't close the gap (Fig. 13, GSM8K, Qwen2.5-3B).
- Saturation is visible at large model size and large N, even on log axes.

## 8. Distillation (§7)

- Distill the top-50 ensemble into one model by SFT on ensemble outputs (hard examples only, 25k responses on 500 training questions, 2 epochs). Cost is about 2% of RandOpt training.
- GSM8K: Qwen2.5-1.5B 58.8 → distilled 74.9 (ensemble 76.4). Qwen2.5-3B 79.8 → 84.3 (ensemble 87.1).

## 9. Types of thickets (§8, Fig. 9)

GSM8K accuracy decomposition on Qwen2.5-3B-Instruct (N=3000, K=50, 1319 test items):

| Method | Total | Strictly correct | Reasoning thicket | Format thicket | Regressions |
|---|---|---|---|---|---|
| Base | 56.1% (strict checker) | 56.1 | — | — | — |
| GRPO | 82.0% | 52.2 | 9.5 | 20.4 | 52 items |
| RandOpt top-1 | 67.9% | 41.4 | 16.7 | 9.9 | 194 items |
| RandOpt K=50 | 86.7% | 55.4 | 12.3 | 19.0 | 9 items |

- A large share of the gains, **for both GRPO and RandOpt**, comes from fixing answer format rather than solving more problems.
- The paper argues thickets come in many kinds: format, reasoning approach, personality, domain knowledge, plus "color thickets" in diffusion models (App. J).

## 10. Sandbagging (§5.3, App. G)

Could random perturbations just be undoing deliberate underperformance? The authors argue no:
- RandOpt improves **OLMo3-7B Base**, whose training data and recipe are open.
- Small models aren't expected to sandbag strategically.
- Test-time majority vote alone doesn't recover the gains.

## 11. Related-work hooks useful for our project

- **Flat minima**: the aggregate pretraining loss can be flat while per-task accuracy landscapes are spiky. The pretrained point may even sit in an accuracy trough for a given task.
- **Lottery tickets**: good inits are rare from scratch, but abundant around pretrained weights.
- **Post-training as selection**: KL-regularized RL as reweighting the pretrained distribution; STaR-style trace selection. RandOpt is "best-of-N in weight space."
- **Spurious rewards**: high density may explain why training on random rewards sometimes works.
- **Baldwin effect / MAML**: pretraining implicitly finds a MAML-like init.
- **Bayesian NNs / PEP** (Mehrtash et al. 2020): Gaussian weight-perturbation ensembles without a selection step.
- **Low-dimensional structure (§9.5)**: intrinsic dimension (Aghajanyan 2020), LoRA, 13-parameter math tuning (Morris 2026), low-dimensional curvature (Liang 2026). Proposed reading: a thicket = a broad pretraining basin ∩ a low-dimensional set of task-relevant directions. **Proposed but not tested.**

## 12. Implications claimed (§10)

- Treat a pretrained model as a **distribution over models**, not a point.
- Understanding pretraining requires looking at the **multi-task** loss landscape, not just the scalar pretraining objective.
- "Pretraining is all you need?": given a good representation, many adaptation methods work about equally well.
- RandOpt suits decentralized, low-communication or federated settings (one score exchange vs T for ES).

## 13. Limitations and open questions (§11) — where our project fits

1. **Needs pretraining.** Useless from scratch, weak on small models.
2. **Capacity for new skills?** Unclear how far random guessing + ensembling can go. Saturation may mean leaving the thicket, where search becomes needle-like again.
3. **Inference cost** is K×. Distillation helps but breaks full parallelism, and the paper's recipe is specific to categorical-answer reasoning tasks.
4. **Majority vote doesn't handle structured prediction** (stories, images, molecules). The only proof of concept is per-step mean ensembling in a diffusion model (App. J).
5. **When and why does pretraining enter the thicket regime?** The mechanism is unexplained. The 1D toy suggests pretraining-task diversity matters. The authors explicitly ask whether that also holds for LLMs and what about the objective or learning dynamics creates thickets.

## 14. Follow-up work (as of Nov 2026) — cite and position against these

- **Aleph Alpha blog, "Good Pretraining, Bad SFT" (~Sep 2026).** Closest to our project. Measures solution density (defined as *retaining* ≥τ of base score, not improving) for **three same-size checkpoints reached by different trajectories**: constant LR, LR cooldown, and checkpoint merge. 100 perturbations, absolute σ=0.005, GSM8K + MBPP. Result: the cooldown checkpoint has the **lowest** density (GSM8K τ=0.90: constant 27%, merge 13%, cooldown 0%). Not a time series over pretraining. **Implication for us:** Pythia's LR follows a cosine decay over the run, so late checkpoints are partly "cooled down". Density could fall late in training because of the LR schedule, and in Pythia that is confounded with training duration.
- **Asilis, Hong, Sharan, "Does Random Search Discover Task Experts? Revisiting Neural Thickets" (arXiv 2611.01262, Nov 2026).** A critique. Concludes that random weight perturbations may be ineffective at finding task experts. Reports that majority voting over K samples from the *base* model often matches or beats RandOpt(N,K). Found that the **released RandOpt code resets the RNG before each tensor, so same-shaped tensors get identical noise**, and that subtractive bf16 restoration leaves artifacts. Code: github.com/asil012/RevisitingNeuralThickets. (Full text not yet reviewed here.)
- **Dufour et al., "Rethinking Neural Thickets Without Weight Perturbations" (arXiv 2610.40649, Oct 2026).** Perturbing a single decoder block, or even just adding a random bias to the output logits of a frozen model, matches or beats full-weight perturbation on most reasoning tasks. Argues the gains come from Perturb-Select-Vote: output diversity + validation selection + voting, not a dense basin. On OLMo-3-7B Countdown, the best selected member gains **11 points on the selection set but only 2.4 on held-out items**. Doesn't study pretraining checkpoints.
- **Modular Norm RandOpt (arXiv 2609.25745, Sep 2026).** Scales noise per tensor by role-specific norms (spectral for linear maps, etc.), so far fewer candidates are needed. Related to our relative-σ control, but used for efficiency, not as a confound check across training. Doesn't study checkpoints.

**Net:** none of these measures density as a time series over pretraining at a fixed model size. But the field now disputes whether the "thicket" is real, so held-out survival and noise controls are central to any claim, not optional extras.

**Gap our project targets:** every LLM scaling result in the paper varies *model size* across a model family (Qwen2.5 0.5B–32B), where size is confounded with data, recipe and model quality. None of them hold the model fixed and vary **pretraining duration**. Pythia's public intermediate checkpoints make that possible. Separately, the density analysis uses a fixed absolute σ, which interacts with weight norms that change over training. That is a methodological point worth controlling for.