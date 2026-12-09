# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "lengths,queries", [([17, 4095, 32768], [17, 1, 19]), ([32768], [256])]
)
@pytest.mark.parametrize("sinks", [0, 8])
def test_simt_sparse_preserves_fp32_sink_correction(lengths, queries, sinks):
    from vllm.models.iquest_m2.decode import attend
    from vllm.models.iquest_m2.flashinfer_sparse import (
        sparse_prefill,
        supports_fp32_decode,
    )

    if not supports_fp32_decode():
        pytest.skip("FlashInfer build does not support FP32 SIMT decode output")
    torch.manual_seed(417)
    dim, page, topk = 128, 16, 2176
    length = max(lengths)
    pages = (length + page - 1) // page
    starts = [0]
    for q in queries:
        starts.append(starts[-1] + q)
    rows = sum(queries)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        block_table=torch.randperm(pages * len(queries), device="cuda")
        .int()
        .view(len(queries), pages),
    )
    cache = torch.randn(
        pages * len(queries), 1, page, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    query = torch.randn(rows, 6, dim, device="cuda", dtype=torch.bfloat16)
    sink = (
        torch.randn(sinks, 1, dim, device="cuda", dtype=torch.bfloat16)
        if sinks
        else None
    )
    pos = torch.cat(
        [torch.arange(n - q, n, device="cuda") for n, q in zip(lengths, queries)]
    )
    scores = torch.randn(rows, (length + 3) // 4, device="cuda")
    blocks = torch.arange(scores.shape[1], device="cuda")[None]
    scores.masked_fill_(blocks * 4 > pos[:, None], -torch.inf)
    forced = (blocks == 0) | (
        (blocks * 4 <= pos[:, None]) & (blocks > pos[:, None] // 4 - 32)
    )
    scores.masked_fill_(forced, torch.finfo(torch.float32).max)
    chosen = scores.argsort(dim=-1, descending=True, stable=True)[:, : topk // 4]
    selected = (
        (chosen[:, :, None] * 4 + torch.arange(4, device="cuda")).flatten(1).int()
    )
    expected = attend(
        query,
        cache,
        meta,
        pos,
        torch.empty_like(query),
        sink=sink,
        window=None,
        selected=selected,
        block_tokens=128,
    )
    result = sparse_prefill(
        query, cache, meta, pos, torch.empty_like(query), sink=sink, selected=selected
    )
    torch.testing.assert_close(result, expected, atol=0.001, rtol=0.01)
    assert float((result.float() - expected.float()).square().mean().sqrt()) < 4e-6
    # A second branch reuses the metadata plan with different selections.
    selected = selected.roll(4, dims=1).contiguous()
    expected = attend(
        query,
        cache,
        meta,
        pos,
        torch.empty_like(query),
        sink=sink,
        window=None,
        selected=selected,
        block_tokens=128,
    )
    result = sparse_prefill(
        query, cache, meta, pos, torch.empty_like(query), sink=sink, selected=selected
    )
    torch.testing.assert_close(result, expected, atol=0.001, rtol=0.01)


def test_simt_sparse_dummy_positions_match_selection():
    from vllm.models.iquest_m2.decode import attend
    from vllm.models.iquest_m2.flashinfer_sparse import (
        sparse_prefill,
        supports_fp32_decode,
    )

    if not supports_fp32_decode():
        pytest.skip("FlashInfer build does not support FP32 SIMT decode output")
    rows, dim, length = 64, 128, 8192
    query = torch.randn(rows, 6, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(
        length // 16, 1, 16, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
        block_table=torch.arange(length // 16, device="cuda", dtype=torch.int32)[None],
    )
    positions = torch.zeros(rows, device="cuda", dtype=torch.int64)
    selected = (
        torch.arange(2176, device="cuda", dtype=torch.int32)[None]
        .expand(rows, -1)
        .contiguous()
    )
    sink = torch.randn(8, 1, dim, device="cuda", dtype=torch.bfloat16)
    expected = attend(
        query,
        cache,
        meta,
        positions,
        torch.empty_like(query),
        sink=sink,
        window=None,
        selected=selected,
        block_tokens=128,
    )
    actual = sparse_prefill(
        query,
        cache,
        meta,
        positions,
        torch.empty_like(query),
        sink=sink,
        selected=selected,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.01)


@pytest.mark.parametrize("requests", [1, 3, 7, 15, 16])
def test_compact_runtime_request_count_matches_physical_pages(requests):
    from vllm.models.iquest_m2.flashinfer_sparse import _compact

    n, topk, page = requests * 3, 8, 16
    starts = torch.arange(0, n + 1, 3, device="cuda", dtype=torch.int32)
    table = torch.randperm(requests * 2, device="cuda").int().reshape(requests, 2)
    selected = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(n, 1)
    # An unaligned view exercises the runtime position-pointer contract.
    positions = torch.full((n + 1,), 17, device="cuda", dtype=torch.int64)[1:]
    indptr = torch.arange(0, (n + 1) * topk, topk, device="cuda", dtype=torch.int32)
    output = torch.full((n * topk,), -1, device="cuda", dtype=torch.int32)
    _compact[(n,)](
        selected,
        positions,
        starts,
        table,
        indptr,
        output,
        2,
        requests,
        32,
        topk,
        page,
        8,
        num_warps=8,
    )
    req = torch.arange(n, device="cuda") // 3
    expected = table[req, 0, None] * page + selected
    assert torch.equal(output.reshape(n, topk), expected)
