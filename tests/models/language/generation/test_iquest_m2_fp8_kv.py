# SPDX-License-Identifier: Apache-2.0
"""Compare FP8 paged kernels against the same cache decoded to BF16."""

from types import SimpleNamespace as S

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("kind", ["swa", "global", "sparse_decode", "sparse_prefill"])
@pytest.mark.parametrize("byte", [False, True])
@pytest.mark.parametrize("queries", [[1, 3], [17, 5], [256, 17]])
def test_fp8_kv_matches_dequantized_cache(kind, byte, queries):
    from vllm.models.iquest_m2.decode import swa_prefill
    from vllm.models.iquest_m2.sparse_decode import sparse_decode
    from vllm.models.iquest_m2.sparse_prefill import tensor_core_prefill

    torch.manual_seed(838)
    page, dim, heads, length, pages, topk = 16, 128, 6, 513, 33, 128
    n = sum(queries)
    ks = torch.tensor(0.037, device="cuda")
    vs = torch.tensor(0.081, device="cuda")
    cache = (torch.randn(2 * pages, 1, page, 2 * dim, device="cuda") * 3).to(
        torch.float8_e4m3fn
    )
    ref = cache.float()
    ref[..., :dim] *= ks
    ref[..., dim:] *= vs
    ref = ref.bfloat16()
    stored = cache.view(torch.uint8) if byte else cache
    table = torch.randperm(2 * pages, device="cuda").int().view(2, pages)
    positions = torch.cat(
        [torch.arange(length - q, length, device="cuda") for q in queries]
    )
    meta = S(
        query_start_loc=torch.tensor(
            [0, queries[0], n], device="cuda", dtype=torch.int32
        ),
        seq_lens=torch.tensor([length] * 2, device="cuda", dtype=torch.int32),
        block_table=table,
        max_seq_len=length,
    )
    query = torch.randn(n, heads, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(8, 1, dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(n, topk, device="cuda").argsort(dim=1).int() * 4
    a = torch.empty_like(query)
    b = torch.empty_like(query)

    def run(c, out, scales):
        kw = dict(sink=sink, **scales)
        if kind in ("swa", "global"):
            return swa_prefill(
                query,
                c,
                meta,
                positions,
                out,
                window=512 if kind == "swa" else 2048,
                **kw,
            )
        fn = sparse_decode if kind == "sparse_decode" else tensor_core_prefill
        return fn(query, c, meta, positions, out, selected=ids, **kw)

    run(ref, a, {})
    run(stored, b, dict(k_scale=ks, v_scale=vs))
    torch.testing.assert_close(b, a, atol=0.0003, rtol=0.008)
    # Different FP32 reduction lowering can perturb near-zero outputs by many
    # ULPs; constrain overall relative RMS as well as each absolute error.
    error = (b.float() - a.float()).square().mean().sqrt()
    assert error / a.float().square().mean().sqrt() < 0.0001
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(stored, b, dict(k_scale=ks, v_scale=vs))
    # Replay with changed inputs and the same scale pointers.
    query.add_(0.125)
    graph.replay()
    run(ref, a, {})
    torch.testing.assert_close(b, a, atol=0.0003, rtol=0.008)
    error = (b.float() - a.float()).square().mean().sqrt()
    assert error / a.float().square().mean().sqrt() < 0.0001


@pytest.mark.parametrize("scale", [0.125, 0.5])
def test_fp8_native_writer_and_paged_reader_share_scale(scale):
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    torch.manual_seed(58)
    n, d, page = 7, 128, 16
    key = torch.randn(n, 1, d, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    cache = torch.zeros(3, 1, page, 2 * d, device="cuda", dtype=torch.uint8)
    kcache, vcache = cache.transpose(1, 2).split(d, dim=-1)
    slots = torch.tensor([15, 16, -1, 1, 31, 32, 0], device="cuda")
    ks = torch.tensor(scale, device="cuda")
    vs = torch.tensor(scale * 2, device="cuda")
    triton_reshape_and_cache_flash(
        key,
        value,
        kcache.view(torch.float8_e4m3fn),
        vcache.view(torch.float8_e4m3fn),
        slots,
        "fp8_e4m3",
        ks,
        vs,
    )
    for i, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        actual = cache[slot // page, 0, slot % page]
        expected = torch.cat((key[i].float() / ks, value[i].float() / vs), -1)
        expected = expected.to(torch.float8_e4m3fn).view(torch.uint8).flatten()
        assert torch.equal(actual, expected)
