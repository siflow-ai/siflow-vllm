# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as S

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("n,length", [(4, 17), (4, 32768), (32, 32768)])
@pytest.mark.parametrize("sinks", [0, 8])
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_online_sparse_decode_fp32_pv_dynamic_graph(n, length, sinks, kv_heads):
    from vllm.models.iquest_m2.sparse_decode import sparse_decode

    torch.manual_seed(338)
    heads, dim, page, topk = 6, 128, 16, 2176
    pages = (length + 15) // page
    cache = torch.randn(
        2 * pages, kv_heads, page, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    query = torch.randn(n, heads, dim, device="cuda", dtype=torch.bfloat16)
    selected = torch.randint(0, length + 3, (n, topk), device="cuda", dtype=torch.int32)
    selected[:, -4:] = length + 3
    sink = (
        torch.randn(sinks, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
        if sinks
        else None
    )
    positions = torch.arange(length - n, length, device="cuda")
    meta = S(
        query_start_loc=torch.tensor(
            [0, n // 2, n - 1], device="cuda", dtype=torch.int32
        ),
        seq_lens=torch.tensor([length, length], device="cuda", dtype=torch.int32),
        block_table=torch.randperm(2 * pages, device="cuda").int().view(2, pages),
    )
    output = torch.empty_like(query)

    def run():
        return sparse_decode(
            query, cache, meta, positions, output, sink=sink, selected=selected
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for boundaries in [[0, n // 2, n - 1], [0, 1, n]]:
        meta.query_start_loc.copy_(torch.tensor(boundaries, device="cuda"))
        positions.copy_(torch.arange(length - n, length, device="cuda"))
        query.add_(0.01)
        graph.replay()
        expected = torch.zeros_like(query)
        for req, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
            for row in range(begin, end):
                ids = selected[row].long()
                valid = (ids < length) & (ids <= positions[row])
                ids = ids.clamp(max=length - 1)
                kv = (
                    cache[meta.block_table[req, ids // page].long(), :, ids % page]
                    .float()
                    .repeat_interleave(heads // kv_heads, 1)
                )
                keys, values = kv[..., :dim], kv[..., dim:]
                score = torch.einsum("hd,khd->hk", query[row].float(), keys) * dim**-0.5
                score.masked_fill_(~valid[None, :], -torch.inf)
                # Sparse P stays FP32, including multiplication by V.
                value = torch.einsum("hk,khd->hd", score.softmax(-1), values)
                if sinks:
                    sk = sink.float().repeat_interleave(heads // kv_heads, 1)
                    ss = torch.einsum("hd,shd->hs", query[row].float(), sk) * dim**-0.5
                    value *= torch.sigmoid(
                        torch.logsumexp(score, -1) - torch.logsumexp(ss, -1)
                    )[:, None]
                expected[row] = value.bfloat16()
        torch.testing.assert_close(output, expected, atol=0.002, rtol=0.01)
