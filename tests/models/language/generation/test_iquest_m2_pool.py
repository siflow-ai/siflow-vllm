# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("rope", [0, 64])
@pytest.mark.parametrize(
    "lengths,queries", [([91, 67, 48], [19, 1, 5]), ([17], [17]), ([32768], [32])]
)
def test_prepared_pool_preserves_scores_and_causality(rope, lengths, queries):
    from vllm.models.iquest_m2.decode import index_scores, prepare_index_pool

    torch.manual_seed(91)
    dim, page, heads = 128, 16, 4
    width = max(lengths)
    pages = (width + page - 1) // page
    cache = torch.randn(
        len(lengths) * pages, 1, page, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    # Nontrivial page mappings also separate different requests' raw history.
    table = (
        torch.randperm(len(lengths) * pages, device="cuda")
        .int()
        .view(len(lengths), pages)
    )
    starts = [0]
    for count in queries:
        starts.append(starts[-1] + count)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        block_table=table,
    )
    pos = torch.cat(
        [torch.arange(n - q, n, device="cuda") for n, q in zip(lengths, queries)]
    )
    query = torch.randn(sum(queries), heads, dim, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(sum(queries), heads, device="cuda", dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        head_dim=dim,
        rope_dim=rope,
        k_norm=SimpleNamespace(
            weight=torch.randn(dim, device="cuda", dtype=torch.bfloat16)
        ),
        rotary_emb=SimpleNamespace(
            inv_freq=10000000.0
            ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)
        ),
    )
    raw = SimpleNamespace(kv_cache=cache)
    baseline = index_scores(query, weights, raw, meta, pos, indexer, width, 1e-6)
    pooled = prepare_index_pool(raw, meta, indexer, width, 1e-6)
    actual = index_scores(
        query, weights, raw, meta, pos, indexer, width, 1e-6, pooled=pooled
    )
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    meta.max_query_len = max(queries)
    tensor_core = index_scores(
        query,
        weights,
        raw,
        meta,
        pos,
        indexer,
        width,
        1e-6,
        pooled=pooled,
        tensor_core=True,
    )
    torch.testing.assert_close(tensor_core, baseline, atol=2e-5, rtol=2e-5)

    if width == 32768:
        from vllm.models.iquest_m2.selection import select_blocks

        expected_ids, _ = select_blocks(
            baseline.clone(), pos, meta, topk=2176, max_len=width
        )
        actual_ids, _ = select_blocks(
            tensor_core.clone(), pos, meta, topk=2176, max_len=width
        )
        assert torch.equal(actual_ids.sort(-1).values, expected_ids.sort(-1).values)
        print("TOPK_ORDER_DIFFERENCES", int((actual_ids != expected_ids).sum()))
    # Changing future members of an unfinished group cannot affect that query.
    row = 0
    token = int(pos[row]) + 1
    if token < lengths[0] and token // 4 == int(pos[row]) // 4:
        cache[table[0, token // page], 0, token % page, :dim] += 100
        changed = prepare_index_pool(raw, meta, indexer, width, 1e-6)
        result = index_scores(
            query, weights, raw, meta, pos, indexer, width, 1e-6, pooled=changed
        )
        torch.testing.assert_close(result[row], actual[row], atol=0, rtol=0)
