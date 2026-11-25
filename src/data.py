"""Dataset loading, fixed 800-example samples (A=200, B=600), A/B splits, prompt templates.

Every task is reduced to a list of `MCExample`s: a context string, a list of
continuation strings (each starting with a single space), and the gold index.
Templates follow lm-evaluation-harness so base accuracies are comparable to
published Pythia numbers. They are fixed: do not tune them on held-out data.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from datasets import load_dataset

SAMPLE_SEED = 0     # data sampling seed (fixed for the whole project)
N_PER_TASK = 800    # examples sampled per task
N_SPLIT_A = 200     # first 200 of the sample -> split A (selection); remaining 600 -> split B (held-out)

# Exact HF dataset IDs, configs, splits and pinned commit SHAs.
DATASET_SPECS = {
    "arc_easy": dict(path="allenai/ai2_arc", name="ARC-Easy", split="test",
                     revision="210d026faf9955653af8916fad021475a3f00453"),
    # Original `ybisk/piqa` uses a loading script, which datasets>=4 refuses to run.
    # `baber/piqa` is a parquet mirror (the one lm-eval-harness uses). Its test
    # labels are hidden (-1), so we sample from validation, as lm-eval does.
    "piqa": dict(path="baber/piqa", name=None, split="validation",
                 revision="142f6d7367fd9877f0fb3b5734ea6a545f54cdd1"),
    "sciq": dict(path="allenai/sciq", name=None, split="test",
                 revision="2c94ad3e1aafab77146f384e23536f97a4849815"),
}
TASKS = tuple(DATASET_SPECS)
CHANCE = {"arc_easy": 0.25, "piqa": 0.5, "sciq": 0.25}


@dataclass(frozen=True)
class MCExample:
    task: str
    uid: str            # stable id: dataset id field, or "<split>:<row index>"
    context: str
    choices: tuple[str, ...]   # continuations, each with a leading space
    gold: int


# ---------------------------------------------------------------- templates
def _fmt_arc(row, idx) -> MCExample | None:
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    if len(texts) != 4:          # 11/2376 test items have 3 or 5 choices; drop them so chance = 25%
        return None
    return MCExample(
        task="arc_easy", uid=row["id"],
        context=f"Question: {row['question']}\nAnswer:",
        choices=tuple(" " + t for t in texts),
        gold=labels.index(row["answerKey"]),
    )


def _fmt_piqa(row, idx) -> MCExample:
    return MCExample(
        task="piqa", uid=f"validation:{idx}",
        context=f"Question: {row['goal']}\nAnswer:",
        choices=(" " + row["sol1"], " " + row["sol2"]),
        gold=int(row["label"]),
    )


def _fmt_sciq(row, idx) -> MCExample:
    # Choices never appear in the prompt (context = support + question only); each
    # is scored as a continuation. lm-eval places the gold answer last. Position doesn't affect per-choice
    # log-likelihoods, but argmax breaks exact ties toward the first index, so we
    # shuffle choice order deterministically per item to avoid a systematic bias.
    opts = [row["distractor1"], row["distractor2"], row["distractor3"], row["correct_answer"]]
    perm = np.random.default_rng([SAMPLE_SEED, idx]).permutation(4)
    support = row["support"].lstrip()
    ctx = f"{support}\nQuestion: {row['question']}\nAnswer:" if support else f"Question: {row['question']}\nAnswer:"
    return MCExample(
        task="sciq", uid=f"test:{idx}",
        context=ctx,
        choices=tuple(" " + opts[j] for j in perm),
        gold=int(np.where(perm == 3)[0][0]),
    )


_FORMATTERS = {"arc_easy": _fmt_arc, "piqa": _fmt_piqa, "sciq": _fmt_sciq}


# ---------------------------------------------------------------- loading
def load_all_examples(task: str) -> list[MCExample]:
    spec = DATASET_SPECS[task]
    ds = load_dataset(spec["path"], spec["name"], split=spec["split"], revision=spec["revision"])
    out = []
    for i, row in enumerate(ds):
        ex = _FORMATTERS[task](row, i)
        if ex is not None:
            out.append(ex)
    return out


def load_task(task: str, n: int = N_PER_TASK, seed: int = SAMPLE_SEED) -> list[MCExample]:
    """Fixed random sample of `n` examples (same for every checkpoint and perturbation)."""
    pool = load_all_examples(task)
    idx = np.random.default_rng(seed).permutation(len(pool))[:n]
    return [pool[i] for i in idx]


def split_ab(examples: list[MCExample], n_a: int = N_SPLIT_A) -> dict[str, list[MCExample]]:
    return {"A": examples[:n_a], "B": examples[n_a:]}


def load_splits(task: str) -> dict[str, list[MCExample]]:
    return split_ab(load_task(task))


def sample_manifest(task: str) -> dict:
    """Record of exactly which items are in A and B (save alongside results)."""
    sp = load_splits(task)
    return {"task": task, **DATASET_SPECS[task], "sample_seed": SAMPLE_SEED,
            "A": [e.uid for e in sp["A"]], "B": [e.uid for e in sp["B"]]}


if __name__ == "__main__":
    for t in TASKS:
        ex = load_splits(t)["A"][0]
        print(f"===== {t}  (gold={ex.gold}) =====")
        print(ex.context, end="")
        for j, c in enumerate(ex.choices):
            print(f"\n   [{j}]{'*' if j == ex.gold else ' '} ->{c!r}", end="")
        print("\n")
