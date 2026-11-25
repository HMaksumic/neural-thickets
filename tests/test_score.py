"""Scoring-path equivalence tests on pythia-70m-deduped (CPU).

The fp64 test is an exact oracle for the *logic*: model in float64 with the two ops HF forces to
fp32 (rotary cos/sin, eager-attention softmax) patched to float64, so all paths must agree to
~1e-12. (Those fp32 ops give results that depend slightly on array length, i.e. on padding.) In fp32 the
paths differ by fp32-level numerics amplified by the model (~1e-2 nats on 70m), so there we
check tolerances and argmax agreement.
"""
import numpy as np
import pytest
import torch
from transformers.models.gpt_neox import modeling_gpt_neox as neox

from src.data import TASKS, load_splits
from src.score import encode, load_model, score, seq_logprobs, seq_logprobs_shared

MODEL, REV, N = "EleutherAI/pythia-70m-deduped", "step143000", 60


def _rotary_fp64(self, x, position_ids):
    freqs = position_ids[..., None].double() * self.inv_freq.to(device=x.device, dtype=torch.float64)
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * self.attention_scaling).to(x.dtype), (emb.sin() * self.attention_scaling).to(x.dtype)


def _eager_fp64(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    w = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask
    w = torch.softmax(w, dim=-1)                         # native dtype (fp64), not forced fp32
    return torch.matmul(w, value).transpose(1, 2).contiguous(), w


@pytest.fixture(scope="module")
def fp64_model(request):
    mp = pytest.MonkeyPatch()
    mp.setattr(neox.GPTNeoXRotaryEmbedding, "forward", _rotary_fp64)
    mp.setattr(neox, "eager_attention_forward", _eager_fp64)
    request.addfinalizer(mp.undo)
    return load_model(MODEL, REV, dtype=torch.float64, attn_implementation="eager")


@pytest.mark.parametrize("task", TASKS)
def test_paths_exact_in_fp64(fp64_model, task):
    model, tok = fp64_model
    enc = encode(tok, load_splits(task)["A"][:N])
    ref = seq_logprobs(model, enc, max_batch_tokens=1)              # one unpadded sequence at a time
    batched = seq_logprobs(model, enc, max_batch_tokens=8192)
    shared = seq_logprobs_shared(model, enc, max_batch_tokens=8192)
    shared1 = seq_logprobs_shared(model, enc, max_batch_tokens=1)  # one example per batch
    for x in (batched, shared, shared1):
        assert not np.isnan(x).any()
        np.testing.assert_allclose(x, ref, rtol=0, atol=1e-9)


@pytest.mark.parametrize("task", TASKS)
def test_shared_matches_uncached_fp32(task):
    model, tok = load_model(MODEL, REV)
    enc = encode(tok, load_splits(task)["A"][:N])
    a, b = score(model, enc), score(model, enc, shared_context=True)
    for st in a:
        assert np.abs(a[st] - b[st]).max() < 0.05
        assert (a[st].argmax(1) == b[st].argmax(1)).mean() >= 0.98
