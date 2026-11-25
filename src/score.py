"""Batched log-likelihood multiple-choice scoring.

Each (example, choice) pair becomes one sequence `context + choice`. We run the
transformer trunk on padded batches, take hidden states only at positions that
predict continuation tokens, apply the LM head there (avoids a full
[batch, seq, vocab] logits tensor), and sum log-probs per continuation.

Scores returned per example x choice:
  sum  : sum of continuation-token log-probs                       (lm-eval `acc`)
  char : sum / len(continuation string in characters)               (lm-eval `acc_norm`)
Missing choices (fewer than max choices) are -inf.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .data import MCExample

SCORE_TYPES = ("sum", "char")
PRIMARY_SCORE = "char"   # frozen 2026-11-24: char-normalized is primary; "sum" is the robustness check


def load_model(name: str, revision: str, device: str = "cpu", dtype=torch.float32,
               attn_implementation: str = "sdpa"):
    """Load a causal LM + tokenizer.

    Numerics note: a right-padded row's scores differ from scoring it alone by
    ~1e-3 nats on pythia-70m (logits reach ~1.6e3). Pad content has no effect
    (mask is correct); the drift is fp reduction order over the padded length,
    under both eager and SDPA. Batch composition is deterministic (stable length
    sort), so every seed/checkpoint sees identical numerics for the same item.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=dtype, attn_implementation=attn_implementation)
    return model.to(device).eval(), tok


@dataclass
class EncodedTask:
    """Pre-tokenized sequences for one list of examples. Tokenizer is shared across checkpoints."""
    seqs: list[list[int]]        # full token ids, context + continuation
    cont_len: np.ndarray         # number of continuation tokens per seq
    ex_idx: np.ndarray           # which example each seq belongs to
    ch_idx: np.ndarray           # which choice
    n_chars: np.ndarray          # len(continuation string)
    gold: np.ndarray             # [n_examples]
    n_choices: int               # max choices per example
    order: np.ndarray            # seq indices sorted by length (desc) for batching

    @property
    def n_examples(self) -> int:
        return len(self.gold)


def encode(tokenizer, examples: list[MCExample], max_len: int = 2048) -> EncodedTask:
    seqs, cont_len, ex_idx, ch_idx, n_chars = [], [], [], [], []
    for i, ex in enumerate(examples):
        ctx_ids = tokenizer.encode(ex.context)
        for j, ch in enumerate(ex.choices):
            # Same convention as lm-eval: tokenize the whole string, then the
            # continuation is whatever follows the context's tokens.
            whole = tokenizer.encode(ex.context + ch)
            assert whole[: len(ctx_ids)] == ctx_ids, f"tokenization boundary mismatch in {ex.uid}"
            n_cont = len(whole) - len(ctx_ids)
            assert n_cont > 0
            whole = whole[-max_len:]                 # left-truncate if needed (keeps continuation)
            seqs.append(whole); cont_len.append(n_cont)
            ex_idx.append(i); ch_idx.append(j); n_chars.append(len(ch))
    lengths = np.array([len(s) for s in seqs])
    return EncodedTask(
        seqs=seqs, cont_len=np.array(cont_len), ex_idx=np.array(ex_idx), ch_idx=np.array(ch_idx),
        n_chars=np.array(n_chars), gold=np.array([ex.gold for ex in examples]),
        n_choices=max(len(ex.choices) for ex in examples),
        order=np.argsort(-lengths, kind="stable"),
    )


def _batches(enc: EncodedTask, max_batch_tokens: int):
    """Yield lists of seq indices whose padded size (n * longest) fits the token budget."""
    batch, longest = [], 0
    for s in enc.order:
        L = len(enc.seqs[s])
        if batch and max(longest, L) * (len(batch) + 1) > max_batch_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(s); longest = max(longest, L)
    if batch:
        yield batch


@torch.inference_mode()
def seq_logprobs(model, enc: EncodedTask, max_batch_tokens: int = 16384, pad_id: int = 0) -> np.ndarray:
    """Sum of continuation-token log-probs for every sequence (fp32), shape [n_seqs]."""
    device = next(model.parameters()).device
    trunk, head = model.base_model, model.get_output_embeddings()
    out = np.empty(len(enc.seqs), dtype=np.float64)
    for batch in _batches(enc, max_batch_tokens):
        B, T = len(batch), max(len(enc.seqs[s]) for s in batch)
        ids = torch.full((B, T), pad_id, dtype=torch.long)
        mask = torch.zeros((B, T), dtype=torch.long)
        rows, pos, tgt, seg = [], [], [], []
        for b, s in enumerate(batch):
            L, k = len(enc.seqs[s]), int(enc.cont_len[s])
            ids[b, :L] = torch.tensor(enc.seqs[s]); mask[b, :L] = 1      # right padding
            p = torch.arange(L - k - 1, L - 1)           # positions whose output predicts cont tokens
            rows.append(torch.full((k,), b)); pos.append(p)
            tgt.append(ids[b, L - k:L]); seg.append(torch.full((k,), b))
        rows, pos, tgt, seg = (torch.cat(x).to(device) for x in (rows, pos, tgt, seg))
        h = trunk(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        logits = head(h[rows, pos]).float()
        lp = torch.log_softmax(logits, dim=-1).gather(1, tgt[:, None]).squeeze(1)
        # per-sequence sum in float64 on CPU (MPS has no float64)
        sums = torch.zeros(B, dtype=torch.float64).index_add_(0, seg.cpu(), lp.cpu().double())
        out[batch] = sums.numpy()
    return out


def score(model, enc: EncodedTask, **kw) -> dict[str, np.ndarray]:
    """Per-example x per-choice scores for each score type, shape [n_examples, n_choices]."""
    lp = seq_logprobs(model, enc, **kw)
    res = {}
    for st, vals in (("sum", lp), ("char", lp / enc.n_chars)):
        m = np.full((enc.n_examples, enc.n_choices), -np.inf)
        m[enc.ex_idx, enc.ch_idx] = vals
        res[st] = m
    return res


def predictions(scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {st: s.argmax(1) for st, s in scores.items()}


def accuracy(pred: np.ndarray, gold: np.ndarray) -> float:
    return float((pred == gold).mean())


def evaluate(model, enc: EncodedTask, **kw) -> dict:
    """Score once; return accuracies, predictions, raw scores and wall time."""
    t0 = time.perf_counter()
    sc = score(model, enc, **kw)
    if next(model.parameters()).device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    pr = predictions(sc)
    return {"acc": {st: accuracy(p, enc.gold) for st, p in pr.items()},
            "pred": pr, "scores": sc, "seconds": dt}
