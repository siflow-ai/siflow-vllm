# SPDX-License-Identifier: Apache-2.0
"""M2 canonical block selection using FlashInfer's stable CUDA top-k."""

import torch

from vllm.triton_utils import tl, triton

from .decode import _request_row


@triton.jit(do_not_specialize=["NREQ"])
def _fixed_scores(
    SCORES,
    POS,
    QSTART,
    N: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    PREFIX: tl.constexpr,
    SUFFIX: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    _, active = _request_row(QSTART, row, NREQ, NR)
    last = tl.load(POS + row) // 4
    value = tl.load(SCORES + row * N + col, col < N, -float("inf"))
    required = ((col < PREFIX) | (col > last - SUFFIX)) & (col <= last)
    value = tl.where(required & active, 3.4028234663852886e38, value)
    value = tl.where(value == 0, 0.0, value)
    tl.store(SCORES + row * N + col, value, col < N)


@triton.jit(do_not_specialize=["NREQ"])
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
    for lane in tl.static_range(4):
        token = ids * 4 + lane
        valid = active & (offsets < K) & (token < length) & (token <= position)
        target = row * TOPK + offsets * 4 + lane
        tl.store(
            OUT + target, tl.where(valid, token, SENTINEL), offsets * 4 + lane < TOPK
        )
        tl.store(VALID + target, valid, offsets * 4 + lane < TOPK)


def select_blocks(scores, positions, meta, *, topk, max_len, prefix=0, suffix=32):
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
        triton.next_power_of_2(requests),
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
    selected = torch.empty((rows, topk), device=scores.device, dtype=torch.int32)
    valid = torch.empty_like(selected, dtype=torch.bool)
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
        triton.next_power_of_2(requests),
        triton.next_power_of_2(max(k, topk // 4)),
    )
    return selected, valid
