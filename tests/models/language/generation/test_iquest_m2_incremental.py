# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as S

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("rope", [0, 64])
def test_incremental_pool_paging_rollback_and_partial_groups(graph, rope):
    from vllm.models.iquest_m2.decode import prepare_index_pool

    torch.manual_seed(141)
    dim, page, cap, nr = 128, 16, 128, 3
    raw = S(
        kv_cache=torch.randn(24, 1, page, 2 * dim, device="cuda", dtype=torch.bfloat16)
    )
    idx = S(
        head_dim=dim,
        rope_dim=rope,
        k_norm=S(weight=torch.randn(dim, device="cuda", dtype=torch.bfloat16)),
        rotary_emb=S(
            inv_freq=10000000.0
            ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)
        ),
    )
    table = torch.randperm(24, device="cuda").int().view(nr, 8)
    lengths = [61, 49, 18]
    starts = [0, 61, 110, 128]
    meta = S(
        max_query_len=61,
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        block_table=table,
    )
    pos = torch.cat([torch.arange(n, device="cuda") for n in lengths])

    def compare(actual, expected):
        # The baseline intentionally leaves tiles beyond the history unwritten.
        complete = (
            torch.arange((cap + 3) // 4, device="cuda")[None, :]
            < meta.seq_lens[:, None] // 4
        )
        assert torch.equal(actual[complete], expected[complete])

    initial = prepare_index_pool(raw, meta, idx, cap, 1e-6, positions=pos)
    compare(initial, prepare_index_pool(raw, meta, idx, cap, 1e-6))
    meta.m2_query_tiles = {}
    meta.max_query_len = 3
    pos = torch.zeros(16, device="cuda", dtype=torch.int64)
    meta.query_start_loc.copy_(torch.tensor([0, 1, 2, 3], device="cuda"))
    pos[:3] = torch.tensor([60, 48, 17], device="cuda")

    def run():
        return prepare_index_pool(raw, meta, idx, cap, 1e-6, positions=pos)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = run()

    for step in range(12):
        counts = [1 + (step + i) % 3 for i in range(nr)]
        if step == 6:
            lengths = [n - 3 for n in lengths]
        starts = [0]
        positions = []
        for i, count in enumerate(counts):
            positions.extend(range(lengths[i], lengths[i] + count))
            lengths[i] += count
            starts.append(starts[-1] + count)
        meta.query_start_loc.copy_(torch.tensor(starts, device="cuda"))
        meta.seq_lens.copy_(torch.tensor(lengths, device="cuda"))
        pos.zero_()
        pos[: len(positions)].copy_(torch.tensor(positions, device="cuda"))
        for req in range(nr):
            p = pos[starts[req] : starts[req + 1]]
            physical = table[req, p // page].long()
            raw.kv_cache[physical, 0, p % page] = torch.randn(
                len(p), 2 * dim, device="cuda", dtype=torch.bfloat16
            )
        if graph:
            g.replay()
            actual = captured
        else:
            meta.m2_query_tiles = {}
            actual = run()
        expected = prepare_index_pool(raw, meta, idx, cap, 1e-6)
        compare(actual, expected)
    # Native block copies and shared immutable prefix pages carry pooled V too.
    source, destination = int(table[0, 0]), int(table[1, 0])
    raw.kv_cache[destination].copy_(raw.kv_cache[source])
    actual = run()
    compare(actual, prepare_index_pool(raw, meta, idx, cap, 1e-6))


@pytest.mark.parametrize("length", [3, 17, 71, 32768])
@pytest.mark.parametrize("topk", [16, 2176])
def test_compact_transport_preserves_every_selected_token(length, topk):
    from vllm.models.iquest_m2.selection import expand_gathered, select_blocks

    torch.manual_seed(981)
    positions = torch.tensor([0, 1, length - 1, 0], device="cuda")
    meta = S(
        query_start_loc=torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([2, length], device="cuda", dtype=torch.int32),
    )
    cap = max(32, length + 5)
    scores = torch.randn(4, (cap + 3) // 4, device="cuda")
    for tied in [False, True]:
        if tied:
            scores.zero_()
        expected, _ = select_blocks(
            scores.clone(), positions, meta, topk=topk, max_len=cap
        )
        compact, _ = select_blocks(
            scores.clone(), positions, meta, topk=topk, max_len=cap, compact=True
        )
        actual = expand_gathered(compact, positions, meta, topk=topk, max_len=cap)
        assert torch.equal(actual, expected)
