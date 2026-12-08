# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as S

import pytest
import torch

from vllm.triton_utils import tl, triton

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


if torch.cuda.is_available():
    from vllm.models.iquest_m2.sparse_prefill import _triplet


@triton.jit
def _reconstruct(P, OUT, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(P + i, i < N, 0.0)
    hi, mid, lo = _triplet(value)
    reconstructed = (
        hi.to(tl.float32) + mid.to(tl.float32) + lo.to(tl.float32)
    ) * 2.0**-32
    tl.store(OUT + i, reconstructed, i < N)


@pytest.mark.parametrize("exponent", [0, 1, 63, 126, 127])
def test_probability_triplets_preserve_every_mantissa(exponent):
    bits = torch.arange(1 << 23, device="cuda", dtype=torch.int32) | (exponent << 23)
    probability = bits.view(torch.float32)
    actual = torch.empty_like(probability)
    _reconstruct[(triton.cdiv(probability.numel(), 1024),)](
        probability, actual, probability.numel(), 1024, enable_fp_fusion=False
    )
    assert torch.equal(actual.view(torch.int32), bits)


def _fixture(dim=128):
    torch.manual_seed(743)
    page, lengths, counts, h = 16, [17, 2047, 32768], [17, 1, 19], 6
    pages = (max(lengths) + 15) // page
    cache = torch.randn(
        3 * pages, 1, page, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    query = torch.randn(sum(counts) + 1, h, dim, device="cuda", dtype=torch.bfloat16)
    starts = [0, 17, 18, 37]
    meta = S(
        max_seq_len=max(lengths),
        max_query_len=max(counts),
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        block_table=torch.randperm(3 * pages, device="cuda").int().view(3, pages),
    )
    positions = torch.cat(
        [
            torch.arange(length - count, length, device="cuda")
            for length, count in zip(lengths, counts)
        ]
        + [torch.zeros(1, device="cuda", dtype=torch.int64)]
    )
    scores = torch.randn(query.shape[0], (max(lengths) + 3) // 4, device="cuda")
    blocks = torch.arange(scores.shape[1], device="cuda")[None]
    scores.masked_fill_(blocks * 4 > positions[:, None], -torch.inf)
    chosen = scores.argsort(dim=-1, descending=True, stable=True)[:, :544]
    selected = (
        (chosen[:, :, None] * 4 + torch.arange(4, device="cuda")).flatten(1).int()
    )
    sink = torch.randn(8, 1, dim, device="cuda", dtype=torch.bfloat16)
    return query, cache, meta, positions, sink, selected


def _reference(query, cache, meta, positions, sink, selected, dtype=None):
    n, h, d = query.shape
    expected = torch.zeros_like(query, dtype=dtype or query.dtype)
    starts = meta.query_start_loc.cpu().tolist()
    for req, (begin, end) in enumerate(zip(starts, starts[1:])):
        for row in range(begin, end):
            ids = selected[row].long()
            valid = (ids <= positions[row]) & (ids < meta.seq_lens[req])
            ids = ids.clamp(max=meta.max_seq_len - 1)
            kv = cache[
                meta.block_table[req, ids // cache.shape[2]].long(),
                0,
                ids % cache.shape[2],
            ].float()
            score = query[row].float() @ kv[:, :d].T * d**-0.5
            score.masked_fill_(~valid[None], -torch.inf)
            value = score.softmax(-1) @ kv[:, d:]
            ss = query[row].float() @ sink[:, 0].float().T * d**-0.5
            value *= torch.sigmoid(
                torch.logsumexp(score, -1) - torch.logsumexp(ss, -1)
            )[:, None]
            expected[row] = value
    return expected


@pytest.mark.parametrize("dim", [32, 128])
def test_guarded_tensor_core_prefill_matches_independent_fp32_oracle(dim):
    from vllm.models.iquest_m2.sparse_prefill import check_domain, tensor_core_prefill

    q, cache, meta, pos, sink, selected = _fixture(dim)
    assert check_domain(q, cache, meta).item() == 1
    actual = tensor_core_prefill(
        q, cache, meta, pos, torch.empty_like(q), sink=sink, selected=selected
    )
    expected = _reference(q, cache, meta, pos, sink, selected)
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.01)
    # Compare the FP32 computation before the final BF16 rounding. One BF16
    # midpoint crossing is a poor aggregate error measure for short sequences.
    fp32 = tensor_core_prefill(
        q,
        cache,
        meta,
        pos,
        torch.empty_like(q, dtype=torch.float32),
        sink=sink,
        selected=selected,
    )
    reference_fp32 = _reference(q, cache, meta, pos, sink, selected, torch.float32)
    torch.testing.assert_close(fp32, reference_fp32, atol=2e-6, rtol=2e-5)
    assert torch.equal(actual, fp32.bfloat16())
    assert bool((actual[-1] == 0).all())


@pytest.mark.parametrize("operand", ["query", "key", "value"])
def test_out_of_domain_dispatches_to_identical_fp32_fallback(operand):
    from vllm.models.iquest_m2.decode import attend
    from vllm.models.iquest_m2.sparse_prefill import check_domain, tensor_core_prefill

    q, cache, meta, pos, sink, selected = _fixture()
    if operand == "query":
        q[0, 0, 0] = 2.0**25
    else:
        physical = int(meta.block_table[0, 0])
        cache[physical, 0, 0, 0 if operand == "key" else q.shape[-1]] = 2.0 ** (
            25 if operand == "key" else 49
        )
    assert check_domain(q, cache, meta).item() == 0
    expected = attend(
        q,
        cache,
        meta,
        pos,
        torch.empty_like(q),
        sink=sink,
        window=None,
        selected=selected,
        block_tokens=128,
    )
    actual = tensor_core_prefill(
        q, cache, meta, pos, torch.empty_like(q), sink=sink, selected=selected
    )
    assert torch.equal(actual, expected)


def test_tensor_core_prefill_preserves_bf16_subnormal_values():
    from vllm.models.iquest_m2.sparse_prefill import tensor_core_prefill

    q, cache, meta, pos, sink, selected = _fixture()
    q.zero_()
    cache.zero_()
    cache[..., q.shape[-1] :].fill_(2.0**-133)
    sink.zero_()
    actual = tensor_core_prefill(
        q, cache, meta, pos, torch.empty_like(q), sink=None, selected=selected
    )
    expected = torch.full_like(q, 2.0**-133)
    expected[-1].zero_()
    assert torch.equal(actual, expected)
