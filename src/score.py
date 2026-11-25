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

    Numerics note: a padded row's scores differ from scoring it alone by up to
    ~1e-2 nats on pythia-70m. Pad content has no effect (mask verified correct).
    Cause: HF computes rotary cos/sin and the eager softmax in fp32 even for fp64
    models, and those fp32 results depend slightly (~1e-7) on array length; small
    Pythia models amplify that ~1e4x through depth. With both ops patched to fp64,
    all paths agree to 1e-9. Batch composition is deterministic (stable length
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
    n_truncated: int = 0         # sequences left-truncated to max_len

    @property
    def n_examples(self) -> int:
        return len(self.gold)


def encode(tokenizer, examples: list[MCExample], max_len: int = 2048) -> EncodedTask:
    seqs, cont_len, ex_idx, ch_idx, n_chars, n_trunc = [], [], [], [], [], 0
    for i, ex in enumerate(examples):
        ctx_ids = tokenizer.encode(ex.context)
        for j, ch in enumerate(ex.choices):
            # Same convention as lm-eval: tokenize the whole string, then the
            # continuation is whatever follows the context's tokens.
            whole = tokenizer.encode(ex.context + ch)
            assert whole[: len(ctx_ids)] == ctx_ids, f"tokenization boundary mismatch in {ex.uid}"
            n_cont = len(whole) - len(ctx_ids)
            assert n_cont > 0
            n_trunc += len(whole) > max_len
            whole = whole[-max_len:]                 # left-truncate if needed (keeps continuation)
            seqs.append(whole); cont_len.append(n_cont)
            ex_idx.append(i); ch_idx.append(j); n_chars.append(len(ch))
    lengths = np.array([len(s) for s in seqs])
    return EncodedTask(
        seqs=seqs, cont_len=np.array(cont_len), ex_idx=np.array(ex_idx), ch_idx=np.array(ch_idx),
        n_chars=np.array(n_chars), gold=np.array([ex.gold for ex in examples]),
        n_choices=max(len(ex.choices) for ex in examples),
        order=np.argsort(-lengths, kind="stable"), n_truncated=n_trunc,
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
        out[batch] = _segment_sums(_token_logprobs(head, h[rows, pos], tgt), seg, B)
    return out


def _token_logprobs(head, h: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """LM head + log-softmax in fp32 at the selected positions only (fp16 logits would be
    quantized to ~0.03-0.5 at Pythia's logit scale)."""
    dt = torch.float64 if h.dtype == torch.float64 else torch.float32     # at least fp32
    w = head.weight.to(dt)
    b = head.bias.to(dt) if getattr(head, "bias", None) is not None else None
    logits = torch.nn.functional.linear(h.to(dt), w, b)
    return torch.log_softmax(logits, dim=-1).gather(1, tgt[:, None]).squeeze(1)


def _segment_sums(lp: torch.Tensor, seg: torch.Tensor, n: int) -> np.ndarray:
    # per-sequence sum in float64 on CPU (MPS has no float64)
    return torch.zeros(n, dtype=torch.float64).index_add_(0, seg.cpu(), lp.cpu().double()).numpy()


@torch.inference_mode()
def seq_logprobs_shared(model, enc: EncodedTask, max_batch_tokens: int = 16384, pad_id: int = 0) -> np.ndarray:
    """Same result as `seq_logprobs`, but each example's context is run once and its KV cache is
    reused for all choices.

    Pass 1: contexts, right-padded (left padding gives fully-masked query rows -> NaN in eager
    attention, which leaks through 0 * NaN). Hidden state at each row's last real token predicts
    every choice's first token.
    Pass 2: continuations (right-padded) on top of the cache repeated C times per example, with
    position ids L + arange(T_cont); pad entries in the cache are masked by the 2-D mask.
    Exact in logic (tests/test_score.py: all paths agree to 1e-9 in fp64 once HF's forced-fp32 ops
    are patched). In fp32 it is not bit-identical to the uncached path, for the same reason the
    uncached path depends on padding: see `load_model`.
    Batch budget: n_examples * C * (T_ctx + T_cont) <= max_batch_tokens (bounds KV-cache memory).
    """
    device = next(model.parameters()).device
    trunk, head = model.base_model, model.get_output_embeddings()
    assert enc.n_truncated == 0, "shared-context path requires untruncated sequences"
    C = enc.n_choices
    seq_of = {}                                   # (example, choice) -> seq index
    for s, (i, j) in enumerate(zip(enc.ex_idx, enc.ch_idx)):
        seq_of[int(i), int(j)] = s
    assert len(seq_of) == enc.n_examples * C, "shared-context path requires a fixed number of choices"
    ctx, conts = [], []
    for i in range(enc.n_examples):
        ss = [seq_of[i, j] for j in range(C)]
        c = [enc.seqs[s][: len(enc.seqs[s]) - int(enc.cont_len[s])] for s in ss]
        assert all(x == c[0] for x in c), "choices of one example must share the context tokens"
        ctx.append(c[0]); conts.append([enc.seqs[s][len(c[0]):] for s in ss])

    order = sorted(range(enc.n_examples), key=lambda i: -len(ctx[i]))   # deterministic (stable)
    batches, cur = [], []
    for i in order:
        cand = cur + [i]
        need = len(cand) * C * (max(len(ctx[k]) for k in cand) + max(len(x) for k in cand for x in conts[k]))
        if cur and need > max_batch_tokens:
            batches.append(cur); cand = [i]
        cur = cand
    if cur:
        batches.append(cur)

    out = np.empty(len(enc.seqs), dtype=np.float64)
    for batch in batches:
        B = len(batch)
        Tc = max(len(ctx[i]) for i in batch)
        Tk = max(len(x) for i in batch for x in conts[i])
        ids_c = torch.full((B, Tc), pad_id, dtype=torch.long)
        mask_c = torch.zeros((B, Tc), dtype=torch.long)
        last = torch.zeros(B, dtype=torch.long)
        ids_k = torch.full((B * C, Tk), pad_id, dtype=torch.long)
        mask_k = torch.zeros((B * C, Tk), dtype=torch.long)
        pos_k = torch.zeros((B * C, Tk), dtype=torch.long)
        sel_rows, sel_pos, tgt, seg, first_rows = [], [], [], [], []
        for b, i in enumerate(batch):
            L = len(ctx[i])
            ids_c[b, :L] = torch.tensor(ctx[i]); mask_c[b, :L] = 1; last[b] = L - 1
            for j in range(C):
                r, x = b * C + j, conts[i][j]; k = len(x)
                ids_k[r, :k] = torch.tensor(x); mask_k[r, :k] = 1
                pos_k[r] = L + torch.arange(Tk)
                # token 0 is predicted by the context's last hidden state; token t>=1 by pass-2 position t-1
                first_rows.append(b)
                sel_rows.append(torch.full((k - 1,), r)); sel_pos.append(torch.arange(k - 1))
                tgt.append(torch.tensor(x)); seg.append(torch.full((k,), r))
        o1 = trunk(input_ids=ids_c.to(device), attention_mask=mask_c.to(device), use_cache=True)
        cache = o1.cache if hasattr(o1, "cache") else o1.past_key_values
        cache.batch_repeat_interleave(C)
        full_mask = torch.cat([mask_c.repeat_interleave(C, 0), mask_k], dim=1)
        o2 = trunk(input_ids=ids_k.to(device), attention_mask=full_mask.to(device),
                   position_ids=pos_k.to(device), cache=cache, use_cache=True)
        h_last = o1.last_hidden_state[torch.arange(B, device=device), last.to(device)]     # [B, d]
        h_first = h_last[torch.tensor(first_rows, device=device)]                          # [B*C, d]
        sel_rows, sel_pos = torch.cat(sel_rows).to(device), torch.cat(sel_pos).to(device)
        h2 = o2.last_hidden_state[sel_rows, sel_pos]
        # assemble in seq order: for each row r, [first token, then the rest]
        h_all, tgt_all, seg_all, off = [], [], [], 0
        for r in range(B * C):
            k = int(seg[r].numel())
            h_all.append(h_first[r:r + 1]); h_all.append(h2[off:off + k - 1]); off += k - 1
        h_all = torch.cat(h_all)
        lp = _token_logprobs(head, h_all, torch.cat(tgt).to(device))
        sums = _segment_sums(lp, torch.cat(seg), B * C)
        for b, i in enumerate(batch):
            for j in range(C):
                out[seq_of[i, j]] = sums[b * C + j]
    return out


def score(model, enc: EncodedTask, shared_context: bool = False, **kw) -> dict[str, np.ndarray]:
    """Per-example x per-choice scores for each score type, shape [n_examples, n_choices]."""
    lp = (seq_logprobs_shared if shared_context else seq_logprobs)(model, enc, **kw)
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
