# SPDX-License-Identifier: Apache-2.0
"""M2 canonical block selection using FlashInfer's stable CUDA top-k."""

from types import SimpleNamespace

import torch

from vllm.triton_utils import tl, triton

from .decode import _request_row, index_scores


@triton.jit(do_not_specialize=["NREQ"], do_not_specialize_on_alignment=["POS"])
def _fixed_scores(
    SCORES,
    POS,
    QSTART,
    N: tl.constexpr,
    NREQ,
    PREFIX: tl.constexpr,
    SUFFIX: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    active = row < tl.load(QSTART + NREQ)
    last = tl.load(POS + row) // 4
    value = tl.load(SCORES + row * N + col, col < N, -float("inf"))
    required = ((col < PREFIX) | (col > last - SUFFIX)) & (col <= last)
    value = tl.where(required & active, 3.4028234663852886e38, value)
    value = tl.where(value == 0, 0.0, value)
    tl.store(SCORES + row * N + col, value, col < N)


@triton.jit(do_not_specialize=["NREQ"], do_not_specialize_on_alignment=["POS"])
def _sort_expand(
    VALUES,
    IDS,
    POS,
    QSTART,
    SEQ,
    OUT,
    VALID,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    SENTINEL: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    B: tl.constexpr,
    COMPACT: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, B)
    value = tl.load(VALUES + row * K + offsets, offsets < K, -float("inf"))
    ids = tl.load(IDS + row * K + offsets, offsets < K, 0xFFFFFFFF).to(tl.uint32)
    bits = value.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
    keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - ids).to(tl.uint64)
    keys = tl.sort(keys, descending=True)
    ids = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int64)
    req, active = _request_row(QSTART, row, NREQ, NR)
    position = tl.load(POS + row)
    length = tl.load(SEQ + req)
    width: tl.constexpr = TOPK // 4 if COMPACT else TOPK
    for lane in tl.static_range(1 if COMPACT else 4):
        token = ids * 4 + lane
        valid = active & (offsets < K) & (token < length) & (token <= position)
        target = row * width + offsets if COMPACT else row * TOPK + offsets * 4 + lane
        tl.store(
            OUT + target, tl.where(valid, token, SENTINEL), offsets * 4 + lane < TOPK
        )
        tl.store(VALID + target, valid, offsets * 4 + lane < TOPK)


def select_blocks(
    scores, positions, meta, *, topk, max_len, prefix=0, suffix=32, compact=False
):
    from flashinfer import top_k

    if topk % 4:
        raise ValueError("M2 selection requires four-token blocks")
    rows, blocks = scores.shape
    requests = meta.query_start_loc.shape[0] - 1
    _fixed_scores[(rows, triton.cdiv(blocks, 256))](
        scores,
        positions,
        meta.query_start_loc,
        blocks,
        requests,
        prefix,
        suffix,
        256,
    )
    k = min(topk // 4, blocks)
    values, ids = top_k(
        scores,
        k,
        deterministic=True,
        tie_break=1,
        dsa_graph_safe=True,
    )
    selected = torch.empty(
        (rows, topk // 4 if compact else topk), device=scores.device, dtype=torch.int32
    )
    valid = torch.empty_like(selected, dtype=torch.bool)
    # Keep one warp of request lanes across changing small-batch boundaries.
    _sort_expand[(rows,)](
        values,
        ids,
        positions,
        meta.query_start_loc,
        meta.seq_lens,
        selected,
        valid,
        k,
        topk,
        max_len,
        requests,
        triton.next_power_of_2(max(32, requests)),
        triton.next_power_of_2(max(k, topk // 4)),
        compact,
    )
    return selected, valid


INDEXER_PARALLEL_MIN_TOKENS = 2048


@triton.jit(do_not_specialize=["NREQ"], do_not_specialize_on_alignment=["POS"])
def _expand_gathered(
    BASE,
    POS,
    QSTART,
    SEQ,
    OUT,
    TOPK: tl.constexpr,
    SENTINEL: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, B)
    base = tl.load(BASE + row * (TOPK // 4) + slot // 4, slot < TOPK, SENTINEL)
    token = base + slot % 4
    req, active = _request_row(QSTART, row, NREQ, NR)
    position = tl.load(POS + row)
    length = tl.load(SEQ + req)
    valid = active & (base < SENTINEL) & (token <= position) & (token < length)
    tl.store(OUT + row * TOPK + slot, tl.where(valid, token, SENTINEL), slot < TOPK)


def expand_gathered(selected, positions, meta, *, topk, max_len):
    output = torch.empty(
        (selected.shape[0], topk), device=selected.device, dtype=torch.int32
    )
    requests = meta.query_start_loc.shape[0] - 1
    _expand_gathered[(selected.shape[0],)](
        selected,
        positions,
        meta.query_start_loc,
        meta.seq_lens,
        output,
        topk,
        max_len,
        requests,
        triton.next_power_of_2(max(32, requests)),
        triton.next_power_of_2(topk),
    )
    return output


def _local_metadata(meta, begin, end):
    return SimpleNamespace(
        query_start_loc=(meta.query_start_loc - begin).clamp(0, end - begin),
        seq_lens=meta.seq_lens,
        block_table=meta.block_table,
        max_query_len=min(meta.max_query_len, end - begin),
    )


def select_index_blocks(
    query,
    weights,
    raw,
    raw_meta,
    meta,
    positions,
    indexer,
    max_len,
    eps,
    pooled,
    *,
    topk,
    prefix=0,
    suffix=32,
    weight_scale=1.0,
    group=None,
):
    """Partition eager query rows; each row retains every Indexer head."""
    rows = query.shape[0]
    parallel = group is not None and rows >= INDEXER_PARALLEL_MIN_TOKENS
    full_positions, full_meta = positions, meta
    if parallel:
        chunk = triton.cdiv(rows, group.world_size)
        begin = min(group.rank_in_group * chunk, rows)
        end = min(begin + chunk, rows)
        query, weights = query[begin:end], weights[begin:end]
        positions = positions[begin:end]
        raw_meta = _local_metadata(raw_meta, begin, end)
        meta = _local_metadata(meta, begin, end)
    if parallel and begin == end:
        selected = torch.empty((0, topk // 4), device=query.device, dtype=torch.int32)
    else:
        scores = index_scores(
            query,
            weights,
            raw,
            raw_meta,
            positions,
            indexer,
            max_len,
            eps,
            pooled=pooled,
            tensor_core=True,
            weight_scale=weight_scale,
        )
        selected, _ = select_blocks(
            scores,
            positions,
            meta,
            topk=topk,
            max_len=max_len,
            prefix=prefix,
            suffix=suffix,
            compact=parallel,
        )
    if parallel:
        if end - begin < chunk:
            selected = torch.nn.functional.pad(
                selected,
                (0, 0, 0, chunk - (end - begin)),
                value=max_len,
            )
        selected = group.all_gather(selected, dim=0)[:rows]
        selected = expand_gathered(
            selected, full_positions, full_meta, topk=topk, max_len=max_len
        )
    return selected
