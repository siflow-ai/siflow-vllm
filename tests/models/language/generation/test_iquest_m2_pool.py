# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("pad_width", [False, True])
@pytest.mark.parametrize("rope", [0, 64])
@pytest.mark.parametrize(
    "lengths,queries", [([91, 67, 48], [19, 1, 5]), ([17], [17]), ([32768], [32])]
)
def test_prepared_pool_preserves_scores_and_causality(
    heads, pad_width, rope, lengths, queries
):
    from vllm.models.iquest_m2.decode import index_scores, prepare_index_pool

    torch.manual_seed(91)
    dim, page = 128, 16
    width = 2 ** max(lengths).bit_length() if pad_width else max(lengths)
    pages = (max(lengths) + page - 1) // page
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

    if max(lengths) == 32768:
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


def test_pooled_graph_changes_request_boundaries_and_partial_groups():
    from types import SimpleNamespace as S

    from vllm.models.iquest_m2 import decode as m

    torch.manual_seed(841)
    d = 128
    cap = 256
    page = 16
    raw = S(
        kv_cache=torch.randn(12, 1, page, 2 * d, device="cuda", dtype=torch.bfloat16)
    )
    meta = S(
        max_query_len=4,
        query_start_loc=torch.tensor([0, 2, 4, 4], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([63, 49, 0], device="cuda", dtype=torch.int32),
        block_table=torch.randperm(12, device="cuda").int().view(3, 4),
    )
    idx = S(
        head_dim=d,
        rope_dim=64,
        k_norm=S(weight=torch.randn(d, device="cuda", dtype=torch.bfloat16)),
        rotary_emb=S(
            inv_freq=10000000.0
            ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)
        ),
    )
    q = torch.randn(8, 4, d, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(8, 4, device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor([61, 62, 47, 48, 0, 0, 0, 0], device="cuda")

    def run():
        return m.index_scores(
            q,
            w,
            raw,
            meta,
            pos,
            idx,
            cap,
            1e-6,
            pooled=m.prepare_index_pool(raw, meta, idx, cap, 1e-6),
            tensor_core=True,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for starts, lengths, positions in [
        ([0, 2, 4, 4], [63, 49, 0], [61, 62, 47, 48]),
        ([0, 0, 3, 5], [0, 51, 64], [48, 49, 50, 62, 63]),
        ([0, 1, 1, 3], [18, 0, 55], [17, 53, 54]),
    ]:
        meta.query_start_loc.copy_(
            torch.tensor(starts, device="cuda", dtype=torch.int32)
        )
        meta.seq_lens.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        pos[: len(positions)].copy_(torch.tensor(positions, device="cuda"))
        ref = m.index_scores(q, w, raw, meta, pos, idx, cap, 1e-6)
        graph.replay()
        torch.cuda.synchronize()
        n = starts[-1]
        torch.testing.assert_close(out[:n], ref[:n], atol=3e-6, rtol=1e-5)
        assert torch.equal(
            out[:n].topk(8).indices.sort().values, ref[:n].topk(8).indices.sort().values
        )


@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize(
    "counts", [[32740, 1, 3, 24], [1, 32767], [32768], [0, 2, 0, 30], [0, 0]]
)
def test_query_tile_queue_handles_long_and_empty_requests(block_size, counts):
    from vllm.models.iquest_m2.decode import query_tiles

    starts = [0]
    expected = []
    for req, count in enumerate(counts):
        expected.extend(
            (req, starts[-1] + offset) for offset in range(0, count, block_size)
        )
        starts.append(starts[-1] + count)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        max_query_len=max(counts),
    )
    requests, rows = query_tiles(meta, starts[-1], block_size)
    n = len(expected)
    assert list(zip(requests[:n].tolist(), rows[:n].tolist())) == expected
    assert bool((requests[n:] == -1).all())


@pytest.mark.parametrize("rows", [9, 17, 33])
def test_empty_indexer_rank_pads_without_launching_zero_row_topk(monkeypatch, rows):
    from vllm.models.iquest_m2 import selection

    monkeypatch.setattr(selection, "INDEXER_PARALLEL_MIN_TOKENS", 1)
    topk, max_len = 16, 128

    class EmptyRank:
        world_size = 8
        rank_in_group = 7

        def all_gather(self, value, dim=0):
            assert value.shape == ((rows + 7) // 8, topk // 4)
            assert bool((value == max_len).all())
            return value.repeat(8, 1)

    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([rows], device="cuda", dtype=torch.int32),
        block_table=torch.arange(8, device="cuda", dtype=torch.int32)[None],
        max_query_len=rows,
    )
    query = torch.empty(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    result = selection.select_index_blocks(
        query,
        query[:, :, 0],
        None,
        meta,
        meta,
        torch.zeros(rows, device="cuda", dtype=torch.int64),
        None,
        max_len,
        1e-6,
        None,
        topk=topk,
        group=EmptyRank(),
    )
    torch.cuda.synchronize()
    assert result.shape == (rows, topk)
    assert bool((result == max_len).all())
