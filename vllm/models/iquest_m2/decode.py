# SPDX-License-Identifier: Apache-2.0
"""Paged prefill/decode kernels with FP32 scores, softmax and accumulators."""

import torch
from triton.language.extra.cuda import libdevice

from vllm.triton_utils import tl, triton


@triton.jit
def _request_row(QSTART, q, NREQ, R: tl.constexpr):
    rows = tl.arange(0, R)
    begin = tl.load(QSTART + rows, rows < NREQ, 0)
    end = tl.load(QSTART + rows + 1, rows < NREQ, 0)
    belongs = (rows < NREQ) & (q >= begin) & (q < end)
    req = tl.sum(tl.where(belongs, rows, 0), 0)
    return req, tl.sum(belongs.to(tl.int32), 0) > 0


@triton.jit(do_not_specialize=["NREQ"])
def _index_scores(
    Q,
    W,
    RAW,
    K_GAMMA,
    INV_FREQ,
    POS,
    QSTART,
    SEQ,
    TABLE,
    OUT,
    q_s0: tl.constexpr,
    q_s1: tl.constexpr,
    w_s0: tl.constexpr,
    raw_sb: tl.constexpr,
    raw_sn: tl.constexpr,
    table_s: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    DH: tl.constexpr,
    PAGE: tl.constexpr,
    NBLOCK: tl.constexpr,
    B: tl.constexpr,
    ROPE: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    blocks = tl.program_id(1) * B + tl.arange(0, B)
    dims = tl.arange(0, D)
    req, active = _request_row(QSTART, row, NREQ, NR)
    length = tl.load(SEQ + req)
    pos = tl.load(POS + row)
    active = active & (length > 0)
    # Fixed-size graph outputs still cover max_model_len. Future pool tiles
    # need only an -inf store, without reading cache or doing normalization.
    if active & (tl.program_id(1) * B * 4 <= pos):
        start = blocks * 4
        count = tl.minimum(4, pos + 1 - start)
        valid = active & (blocks < NBLOCK) & (count > 0)
        count = tl.maximum(count, 1)
        pooled = tl.full((B, D), 0, tl.float32)
        for offset in range(4):
            token = start + offset
            mask = valid & (token <= pos) & (token < length)
            page = tl.load(TABLE + req * table_s + token // PAGE, mask, 0)
            raw = tl.load(
                RAW
                + page[:, None].to(tl.int64) * raw_sb
                + (token % PAGE)[:, None] * raw_sn
                + dims[None, :],
                mask[:, None],
                0,
            ).to(tl.float32)
            pooled += raw
        pooled = (pooled / count[:, None]).to(tl.bfloat16)
        inv_rms = tl.rsqrt(
            tl.sum(pooled.to(tl.float32) * pooled.to(tl.float32), 1) / D + EPS
        ).to(tl.bfloat16)
        normalized = (pooled.to(tl.float32) * inv_rms[:, None].to(tl.float32)).to(
            tl.bfloat16
        )
        gamma = tl.load(K_GAMMA + dims)
        normalized = (normalized.to(tl.float32) * gamma[None, :].to(tl.float32)).to(
            tl.bfloat16
        )
        # Match prepare_mean_keys: BF16 cosine/sine, rounded products, then sum.
        if ROPE > 0:
            half = ROPE // 2
            paired = tl.where(dims < half, dims + half, dims - half)
            # Gather along the contiguous vector axis without re-reading raw KV.
            rotated = tl.gather(normalized, tl.broadcast_to(paired[None, :], (B, D)), 1)
            rotated = tl.where(
                dims[None, :] < half, -rotated.to(tl.float32), rotated.to(tl.float32)
            )
            inv = tl.load(INV_FREQ + dims % half, dims < ROPE, 0)
            angle = start[:, None].to(tl.float32) * inv[None, :]
            cosine = libdevice.cos(angle).to(tl.bfloat16)
            sine = libdevice.sin(angle).to(tl.bfloat16)
            first = (normalized.to(tl.float32) * cosine.to(tl.float32)).to(tl.bfloat16)
            second = (rotated * sine.to(tl.float32)).to(tl.bfloat16)
            transformed = (first.to(tl.float32) + second.to(tl.float32)).to(tl.bfloat16)
            normalized = tl.where(dims[None, :] < ROPE, transformed, normalized)
        heads = tl.arange(0, DH)
        query = tl.load(
            Q + row * q_s0 + heads[:, None] * q_s1 + dims[None, :],
            heads[:, None] < H,
            0,
        ).to(tl.float32)
        dots = tl.sum(query[:, None, :] * normalized[None, :, :].to(tl.float32), 2)
        weights = tl.load(W + row * w_s0 + heads, heads < H, 0).to(tl.float32)
        weights = (weights * WEIGHT_SCALE).to(tl.bfloat16).to(tl.float32)
        scores = tl.sum(tl.maximum(dots, 0) * weights[:, None], 0) * SCALE
        scores = tl.where(valid, scores, -float("inf"))
        tl.store(OUT + row * NBLOCK + blocks, scores, blocks < NBLOCK)
    else:
        tl.store(OUT + row * NBLOCK + blocks, -float("inf"), blocks < NBLOCK)


@triton.jit(do_not_specialize=["NREQ"])
def _attention(
    Q,
    CACHE,
    SELECTED,
    SINK,
    POS,
    QSTART,
    SEQ,
    TABLE,
    OUT,
    K_SCALE,
    V_SCALE,
    q_s0: tl.constexpr,
    q_s1: tl.constexpr,
    cache_sb: tl.constexpr,
    cache_sh: tl.constexpr,
    cache_sn: tl.constexpr,
    table_s: tl.constexpr,
    sink_s0: tl.constexpr,
    sink_s1: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    D: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    NSINK: tl.constexpr,
    BSINK: tl.constexpr,
    SPARSE: tl.constexpr,
    B: tl.constexpr,
    SCALE: tl.constexpr,
    BYTE_CACHE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    row, head = tl.program_id(0) // HQ, tl.program_id(0) % HQ
    req, active = _request_row(QSTART, row, NREQ, NR)
    length = tl.load(SEQ + req)
    pos = tl.load(POS + row)
    active = active & (length > 0)
    kv_head = head // (HQ // HKV)
    dims = tl.arange(0, D)
    query = tl.load(Q + row * q_s0 + head * q_s1 + dims).to(tl.float32)
    if SPARSE:
        start = 0
        end = TOPK
    else:
        start = tl.maximum(0, pos - WINDOW) if WINDOW >= 0 else 0
        end = tl.minimum(length, pos + 1)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    offsets = tl.arange(0, B)
    for block in range(tl.cdiv(end - start, B)):
        slots = start + block * B + offsets
        if SPARSE:
            tokens = tl.load(SELECTED + row * TOPK + slots, slots < TOPK, 0)
            valid = (slots < TOPK) & (tokens < length) & (tokens <= pos)
        else:
            tokens = slots
            valid = slots < end
        valid = valid & active
        pages = tl.load(TABLE + req * table_s + tokens // PAGE, valid, 0)
        base = (
            pages[:, None].to(tl.int64) * cache_sb
            + kv_head * cache_sh
            + (tokens % PAGE)[:, None] * cache_sn
        )
        key = tl.load(CACHE + base + dims[None, :], valid[:, None])
        if BYTE_CACHE:
            key = key.to(tl.float8e4nv, bitcast=True)
        key = tl.where(valid[:, None], key.to(tl.float32), 0.0)
        if HAS_SCALE:
            key = (key * tl.load(K_SCALE)).to(tl.bfloat16).to(tl.float32)
        scores = tl.sum(query[None, :] * key, 1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, 0))
        alpha = tl.where(next_max != -float("inf"), tl.exp(maximum - next_max), 0)
        probabilities = tl.where(valid, tl.exp(scores - next_max), 0)
        denominator = denominator * alpha + tl.sum(probabilities, 0)
        maximum = next_max
    lse = maximum + tl.log(denominator)
    sink_lse = tl.full((), -float("inf"), tl.float32)
    if NSINK > 0:
        sinks = tl.arange(0, BSINK)
        sink = tl.load(
            SINK + sinks[:, None] * sink_s0 + kv_head * sink_s1 + dims[None, :],
            sinks[:, None] < NSINK,
            0,
        ).to(tl.float32)
        sink_scores = tl.sum(query[None, :] * sink, 1) * SCALE
        sink_scores = tl.where(sinks < NSINK, sink_scores, -float("inf"))
        sink_max = tl.max(sink_scores, 0)
        sink_lse = sink_max + tl.log(tl.sum(tl.exp(sink_scores - sink_max), 0))
    if not SPARSE:
        total_max = tl.maximum(lse, sink_lse)
        lse = total_max + tl.log(tl.exp(lse - total_max) + tl.exp(sink_lse - total_max))
    accumulator = tl.full((D,), 0, tl.float32)
    for block in range(tl.cdiv(end - start, B)):
        slots = start + block * B + offsets
        if SPARSE:
            tokens = tl.load(SELECTED + row * TOPK + slots, slots < TOPK, 0)
            valid = (slots < TOPK) & (tokens < length) & (tokens <= pos)
        else:
            tokens = slots
            valid = slots < end
        valid = valid & active
        pages = tl.load(TABLE + req * table_s + tokens // PAGE, valid, 0)
        base = (
            pages[:, None].to(tl.int64) * cache_sb
            + kv_head * cache_sh
            + (tokens % PAGE)[:, None] * cache_sn
        )
        key = tl.load(CACHE + base + dims[None, :], valid[:, None])
        value = tl.load(CACHE + base + D + dims[None, :], valid[:, None])
        if BYTE_CACHE:
            key = key.to(tl.float8e4nv, bitcast=True)
            value = value.to(tl.float8e4nv, bitcast=True)
        key = tl.where(valid[:, None], key.to(tl.float32), 0.0)
        value = tl.where(valid[:, None], value.to(tl.float32), 0.0)
        if HAS_SCALE:
            key = (key * tl.load(K_SCALE)).to(tl.bfloat16).to(tl.float32)
            value = (value * tl.load(V_SCALE)).to(tl.bfloat16).to(tl.float32)
        scores = tl.sum(query[None, :] * key, 1) * SCALE
        probability = tl.where(valid, tl.exp(scores - lse), 0)
        if not SPARSE:
            probability = probability.to(tl.bfloat16).to(tl.float32)
        accumulator += tl.sum(probability[:, None] * value, 0)
    if SPARSE and NSINK > 0:
        factor = 1 / (1 + tl.exp(sink_lse - lse))
        accumulator *= factor
    accumulator = tl.where(active & (denominator > 0), accumulator, 0)
    tl.store(OUT + row * HQ * D + head * D + dims, accumulator)


def index_scores(
    query,
    weights,
    raw_layer,
    meta,
    positions,
    indexer,
    max_len,
    eps,
    weight_scale=1.0,
    pool_blocks=16,
    num_warps=8,
):
    blocks = triton.cdiv(max_len, 4)
    scores = torch.empty(
        (query.shape[0], blocks), dtype=torch.float32, device=query.device
    )
    cache = raw_layer.kv_cache
    _index_scores[(query.shape[0], triton.cdiv(blocks, pool_blocks))](
        query,
        weights,
        cache,
        indexer.k_norm.weight,
        indexer.rotary_emb.inv_freq,
        positions,
        meta.query_start_loc,
        meta.seq_lens,
        meta.block_table,
        scores,
        query.stride(0),
        query.stride(1),
        weights.stride(0),
        cache.stride(0),
        cache.stride(2),
        meta.block_table.stride(0),
        meta.query_start_loc.shape[0] - 1,
        triton.next_power_of_2(meta.query_start_loc.shape[0] - 1),
        indexer.head_dim,
        query.shape[1],
        triton.next_power_of_2(query.shape[1]),
        cache.shape[2],
        blocks,
        pool_blocks,
        indexer.rope_dim,
        eps,
        indexer.head_dim**-0.5,
        weight_scale,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return scores


def attend(
    query,
    cache,
    meta,
    positions,
    output,
    *,
    sink,
    window,
    selected=None,
    k_scale=None,
    v_scale=None,
    block_tokens=32,
    num_warps=4,
):
    sparse = selected is not None
    dim = query.shape[2]
    _attention[(query.shape[0] * query.shape[1],)](
        query,
        cache,
        selected if sparse else query,
        sink if sink is not None else query,
        positions,
        meta.query_start_loc,
        meta.seq_lens,
        meta.block_table,
        output,
        k_scale if k_scale is not None else query,
        v_scale if v_scale is not None else query,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        meta.block_table.stride(0),
        sink.stride(0) if sink is not None else 0,
        sink.stride(1) if sink is not None else 0,
        meta.query_start_loc.shape[0] - 1,
        triton.next_power_of_2(meta.query_start_loc.shape[0] - 1),
        dim,
        query.shape[1],
        cache.shape[1],
        cache.shape[2],
        selected.shape[1] if sparse else 0,
        window if window is not None else -1,
        sink.shape[0] if sink is not None else 0,
        triton.next_power_of_2(sink.shape[0]) if sink is not None else 1,
        sparse,
        block_tokens,
        dim**-0.5,
        cache.dtype == torch.uint8,
        k_scale is not None,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return output
