# SPDX-License-Identifier: Apache-2.0
"""Online paged Sparse decode with FP32 probabilities, PV and sink correction."""

import torch

from vllm.models.iquest_m2.decode import _request_row
from vllm.triton_utils import tl, triton

from .kv_cache import CACHE_DTYPES, decode_kv, validate_cache


@triton.jit
def _partial(
    Q,
    CACHE,
    IDS,
    POS,
    QSTART,
    SEQ,
    TABLE,
    VALUE,
    LSE,
    KS,
    VS,
    FP8: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    CS: tl.constexpr,
    CH: tl.constexpr,
    CN: tl.constexpr,
    TS: tl.constexpr,
    NR: tl.constexpr,
    R: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TOP: tl.constexpr,
    SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
    B: tl.constexpr,
):
    row, head, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    req, active = _request_row(QSTART, row, NR, R)
    pos = tl.load(POS + row)
    length = tl.load(SEQ + req)
    kvhead = head // (HQ // HKV)
    d = tl.arange(0, D)
    slot = tl.arange(0, B)
    q = tl.load(Q + row * QS + head * QH + d).to(tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    den = tl.full((), 0, tl.float32)
    acc = tl.full((D,), 0, tl.float32)
    for chunk in range(triton.cdiv(CHUNK, B)):
        index = part * CHUNK + chunk * B + slot
        token = tl.load(IDS + row * TOP + index, index < TOP, 0)
        valid = (
            active & (index < TOP) & (token >= 0) & (token <= pos) & (token < length)
        )
        page = tl.load(TABLE + req * TS + token // PAGE, valid, 0)
        base = (
            page[:, None].to(tl.int64) * CS + kvhead * CH + (token % PAGE)[:, None] * CN
        )
        key = decode_kv(
            tl.load(CACHE + base + d[None, :], valid[:, None], 0), KS, FP8
        ).to(tl.float32)
        value = decode_kv(
            tl.load(CACHE + base + D + d[None, :], valid[:, None], 0), VS, FP8
        ).to(tl.float32)
        score = tl.sum(q[None, :] * key, 1) * (D**-0.5)
        score = tl.where(valid, score, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(score, 0))
        alpha = tl.where(next_max != -float("inf"), tl.exp(maximum - next_max), 0)
        p = tl.where(valid, tl.exp(score - next_max), 0)
        acc = acc * alpha + tl.sum(p[:, None] * value, 0)
        den = den * alpha + tl.sum(p, 0)
        maximum = next_max
    offset = (row * HQ + head) * SPLITS + part
    tl.store(VALUE + offset * D + d, tl.where(den > 0, acc / den, 0))
    tl.store(LSE + offset, tl.where(den > 0, maximum + tl.log(den), -float("inf")))


@triton.jit
def _merge(
    Q,
    SINK,
    VALUE,
    LSE,
    OUT,
    QS: tl.constexpr,
    QH: tl.constexpr,
    SS: tl.constexpr,
    SH: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    PS: tl.constexpr,
    NS: tl.constexpr,
    BS: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    part = tl.arange(0, PS)
    d = tl.arange(0, D)
    base = (row * HQ + head) * SPLITS
    lse = tl.load(LSE + base + part, part < SPLITS, -float("inf"))
    maximum = tl.max(lse, 0)
    p = tl.where(lse != -float("inf"), tl.exp(lse - maximum), 0)
    den = tl.sum(p, 0)
    values = tl.load(
        VALUE + (base + part[:, None]) * D + d[None, :], (part < SPLITS)[:, None], 0
    )
    acc = tl.sum(values * p[:, None], 0) / tl.where(den > 0, den, 1)
    if NS > 0:
        s = tl.arange(0, BS)
        q = tl.load(Q + row * QS + head * QH + d).to(tl.float32)
        sink = tl.load(
            SINK + s[:, None] * SS + (head // (HQ // HKV)) * SH + d[None, :],
            (s < NS)[:, None],
            0,
        ).to(tl.float32)
        scores = tl.sum(q[None, :] * sink, 1) * (D**-0.5)
        scores = tl.where(s < NS, scores, -float("inf"))
        sm = tl.max(scores, 0)
        sink_lse = sm + tl.log(tl.sum(tl.exp(scores - sm), 0))
        combined_lse = maximum + tl.log(den)
        acc *= 1 / (1 + tl.exp(sink_lse - combined_lse))
    tl.store(OUT + (row * HQ + head) * D + d, tl.where(den > 0, acc, 0))


def sparse_decode(
    query, cache, meta, positions, output, *, sink, selected, k_scale=None, v_scale=None
):
    cache = validate_cache(cache, k_scale, v_scale)
    block_tokens = 128
    splits = 8 if query.shape[0] * query.shape[1] < 96 else 1
    assert query.dtype == torch.bfloat16 and cache.dtype in CACHE_DTYPES
    n, h, d = query.shape
    partial = torch.empty(n, h, splits, d, device=query.device, dtype=torch.float32)
    lse = torch.empty(n, h, splits, device=query.device, dtype=torch.float32)
    chunk = triton.cdiv(selected.shape[1], splits * block_tokens) * block_tokens
    _partial[(n, h, splits)](
        query,
        cache,
        selected,
        positions,
        meta.query_start_loc,
        meta.seq_lens,
        meta.block_table,
        partial,
        lse,
        k_scale if k_scale is not None else query,
        v_scale if v_scale is not None else query,
        cache.dtype != torch.bfloat16,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        meta.block_table.stride(0),
        meta.query_start_loc.shape[0] - 1,
        triton.next_power_of_2(meta.query_start_loc.shape[0] - 1),
        h,
        cache.shape[1],
        d,
        cache.shape[2],
        selected.shape[1],
        splits,
        chunk,
        block_tokens,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _merge[(n, h)](
        query,
        sink if sink is not None else query,
        partial,
        lse,
        output,
        query.stride(0),
        query.stride(1),
        sink.stride(0) if sink is not None else 0,
        sink.stride(1) if sink is not None else 0,
        h,
        cache.shape[1],
        d,
        splits,
        triton.next_power_of_2(splits),
        sink.shape[0] if sink is not None else 0,
        triton.next_power_of_2(sink.shape[0]) if sink is not None else 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
