# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "lengths,queries", [([91, 67, 48], [19, 1, 5]), ([17], [17]), ([32768], [2048])]
)
@pytest.mark.parametrize("sinks", [0, 8])
def test_tiled_swa_preserves_probability_precision(lengths, queries, sinks):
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
        query, cache, meta, pos, torch.empty_like(query), sink=sink, window=512
    )
    # Both use BF16 normalized P and FP32 QK/PV accumulation. Different QK
    # reduction orders can cross a BF16 probability rounding boundary.
    torch.testing.assert_close(actual, baseline, atol=0.001, rtol=0.02)
    assert float((actual.float() - baseline.float()).square().mean().sqrt()) < 3e-5
