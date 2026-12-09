# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "lengths,queries", [([91, 67, 48], [19, 1, 5]), ([17], [17]), ([32768], [2048])]
)
@pytest.mark.parametrize("sinks", [0, 8])
@pytest.mark.parametrize("block_query", [32, 64])
def test_tiled_swa_preserves_probability_precision(
    lengths, queries, sinks, block_query
):
    from vllm.models.iquest_m2.decode import attend, swa_prefill

    torch.manual_seed(57)
    dim, page, heads = 128, 16, 6
    pages = (max(lengths) + page - 1) // page
    cache = torch.randn(
        len(lengths) * pages, 1, page, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    table = (
        torch.randperm(len(lengths) * pages, device="cuda")
        .int()
        .view(len(lengths), pages)
    )
    starts = [0]
    for count in queries:
        starts.append(starts[-1] + count)
    meta = SimpleNamespace(
        max_query_len=max(queries),
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        block_table=table,
    )
    pos = torch.cat(
        [torch.arange(n - q, n, device="cuda") for n, q in zip(lengths, queries)]
    )
    query = torch.randn(sum(queries), heads, dim, device="cuda", dtype=torch.bfloat16)
    sink = (
        torch.randn(sinks, 1, dim, device="cuda", dtype=torch.bfloat16)
        if sinks
        else None
    )
    baseline = attend(
        query,
        cache,
        meta,
        pos,
        torch.empty_like(query),
        sink=sink,
        window=512,
        block_tokens=128,
    )
    actual = swa_prefill(
        query,
        cache,
        meta,
        pos,
        torch.empty_like(query),
        sink=sink,
        window=512,
        block_query=block_query,
    )
    # Both use BF16 normalized P and FP32 QK/PV accumulation. Different QK
    # reduction orders can cross a BF16 probability rounding boundary.
    torch.testing.assert_close(actual, baseline, atol=0.001, rtol=0.02)
    assert float((actual.float() - baseline.float()).square().mean().sqrt()) < 3e-5


@pytest.mark.parametrize("window", [512, 131072])
@pytest.mark.parametrize("queries", [[1, 2, 0], [2, 4, 1]])
@pytest.mark.parametrize("sinks", [0, 8])
def test_tiled_decode_replays_dynamic_metadata(window, queries, sinks):
    from vllm.models.iquest_m2.decode import attend, swa_prefill

    torch.manual_seed(357)
    dim, page, heads, pages = 128, 16, 6, 2048
    lengths = [32768, 2047, 91]
    cache = torch.randn(
        3 * pages, 1, page, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    table = torch.randperm(3 * pages, device="cuda").int().view(3, pages)
    starts = [0]
    for count in queries:
        starts.append(starts[-1] + count)
    meta = SimpleNamespace(
        max_query_len=max(queries),
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        block_table=table,
    )
    n = sum(queries) + 1  # Last row is graph padding, outside QSTART.
    pos = torch.cat(
        [
            torch.arange(length - count, length, device="cuda")
            for length, count in zip(lengths, queries)
        ]
        + [torch.zeros(1, device="cuda", dtype=torch.int64)]
    )
    q = torch.randn(n, heads, dim, device="cuda", dtype=torch.bfloat16)
    sink = (
        torch.randn(sinks, 1, dim, device="cuda", dtype=torch.bfloat16)
        if sinks
        else None
    )

    def run():
        return swa_prefill(
            q,
            cache,
            meta,
            pos,
            torch.zeros_like(q),
            sink=sink,
            window=window,
            block_query=16,
            block_key=128,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for decrement in [0, 19]:
        if decrement:
            meta.seq_lens.sub_(decrement)
            pos[:-1].sub_(decrement)
            meta.block_table.copy_(meta.block_table.roll(1, dims=0))
        graph.replay()
        expected = attend(
            q,
            cache,
            meta,
            pos,
            torch.zeros_like(q),
            sink=sink,
            window=window,
            block_tokens=128,
        )
        torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.02)
        assert float((actual.float() - expected.float()).square().mean().sqrt()) < 3e-5
        assert torch.count_nonzero(actual[-1]) == 0
