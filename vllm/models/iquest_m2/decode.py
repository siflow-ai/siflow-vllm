# SPDX-License-Identifier: Apache-2.0
"""Paged prefill/decode kernels with FP32 scores, softmax and accumulators."""

import torch
from triton.language.extra.cuda import libdevice

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import tl, triton

from .kv_cache import decode_kv, validate_cache


@triton.jit
def _request_row(QSTART, q, NREQ, R: tl.constexpr):
    rows = tl.arange(0, R)
    begin = tl.load(QSTART + rows, rows < NREQ, 0)
    end = tl.load(QSTART + rows + 1, rows < NREQ, 0)
    belongs = (rows < NREQ) & (q >= begin) & (q < end)
    req = tl.sum(tl.where(belongs, rows, 0), 0)
    return req, tl.sum(belongs.to(tl.int32), 0) > 0


@triton.jit
def _pool_keys(
    RAW,
    TABLE,
    K_GAMMA,
    INV_FREQ,
    req,
    start,
    count,
    valid,
    length,
    pos,
    raw_sb: tl.constexpr,
    raw_sn: tl.constexpr,
    table_s: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    ROPE: tl.constexpr,
    EPS: tl.constexpr,
):
    dims = tl.arange(0, D)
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
    return normalized


@triton.jit
def _prepare_pool(
    RAW,
    TABLE,
    SEQ,
    K_GAMMA,
    INV_FREQ,
    OUT,
    raw_sb: tl.constexpr,
    raw_sn: tl.constexpr,
    table_s: tl.constexpr,
    PAGE: tl.constexpr,
    NBLOCK: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    ROPE: tl.constexpr,
    EPS: tl.constexpr,
):
    req = tl.program_id(0)
    blocks = tl.program_id(1) * B + tl.arange(0, B)
    length = tl.load(SEQ + req)
    if tl.program_id(1) * B * 4 < length:
        start = blocks * 4
        valid = (blocks < NBLOCK) & (start + 4 <= length)
        keys = _pool_keys(
            RAW,
            TABLE,
            K_GAMMA,
            INV_FREQ,
            req,
            start,
            tl.full((B,), 4, tl.int32),
            valid,
            length,
            length - 1,
            raw_sb,
            raw_sn,
            table_s,
            PAGE,
            D,
            B,
            ROPE,
            EPS,
        )
        dims = tl.arange(0, D)
        tl.store(
            OUT + (req * NBLOCK + blocks[:, None]) * D + dims[None, :],
            keys,
            (blocks < NBLOCK)[:, None],
        )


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
    POOL,
    USE_POOL: tl.constexpr,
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
        if USE_POOL:
            normalized = tl.load(
                POOL + (req * NBLOCK + blocks[:, None]) * D + dims[None, :],
                ((blocks < NBLOCK) & (blocks * 4 < length))[:, None],
                0,
            )
            # The query's final group can contain one to three tokens. Its
            # causal mean cannot use the completed group of later queries.
            if (pos % 4 != 3) & (tl.program_id(1) == pos // (4 * B)):
                partial = _pool_keys(
                    RAW,
                    TABLE,
                    K_GAMMA,
                    INV_FREQ,
                    req,
                    start,
                    count,
                    valid,
                    length,
                    pos,
                    raw_sb,
                    raw_sn,
                    table_s,
                    PAGE,
                    D,
                    B,
                    ROPE,
                    EPS,
                )
                normalized = tl.where(
                    (blocks == pos // 4)[:, None], partial, normalized
                )
        else:
            normalized = _pool_keys(
                RAW,
                TABLE,
                K_GAMMA,
                INV_FREQ,
                req,
                start,
                count,
                valid,
                length,
                pos,
                raw_sb,
                raw_sn,
                table_s,
                PAGE,
                D,
                B,
                ROPE,
                EPS,
            )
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
def _build_query_tiles(
    QSTART,
    REQUEST,
    ROW,
    NREQ,
    NR: tl.constexpr,
    BQ: tl.constexpr,
    BT: tl.constexpr,
):
    req = tl.program_id(0)
    requests = tl.arange(0, NR)
    starts = tl.load(QSTART + requests, requests < NREQ, 0)
    ends = tl.load(QSTART + requests + 1, requests < NREQ, 0)
    counts = tl.cdiv(ends - starts, BQ)
    offset = tl.sum(tl.where(requests < req, counts, 0), 0)
    begin = tl.load(QSTART + req)
    end = tl.load(QSTART + req + 1)
    lane = tl.arange(0, BT)
    for chunk in range(tl.cdiv(end - begin, BT * BQ)):
        tile = chunk * BT + lane
        valid = tile * BQ < end - begin
        tl.store(REQUEST + offset + tile, req, valid)
        tl.store(ROW + offset + tile, begin + tile * BQ, valid)


def query_tiles(meta, num_queries, block_size):
    """Compact nonempty request tiles without synchronizing GPU metadata to CPU."""
    queues = getattr(meta, "m2_query_tiles", None)
    if queues is None:
        queues = meta.m2_query_tiles = {}
    requests = meta.query_start_loc.shape[0] - 1
    created = block_size not in queues
    if created:
        capacity = triton.cdiv(num_queries, block_size) + requests
        req = torch.empty(
            (capacity,), dtype=torch.int32, device=meta.query_start_loc.device
        )
        row = torch.empty_like(req)
        queues[block_size] = req, row
    capturing = torch.cuda.is_current_stream_capturing()
    needs_build = created or capturing
    built = None
    key = (id(meta), block_size, capturing)
    if is_forward_context_available():
        context = get_forward_context()
        if context.batch_descriptor is None and context.ubatch_slices is None:
            # V2 FULL capture/eager creates a fresh ForwardContext per call.
            # Layers in a KV group share metadata and therefore this queue.
            # Keep PW/DBO's existing rebuild behavior across their segments.
            built = context.additional_kwargs.setdefault("m2_built_query_tiles", set())
            needs_build = created or key not in built
    if needs_build:
        req, row = queues[block_size]
        # Graph replay can change request boundaries in the same padded batch.
        # Clear unused queue entries before rebuilding the active tiles.
        req.fill_(-1)
        _build_query_tiles[(requests,)](
            meta.query_start_loc,
            req,
            row,
            requests,
            triton.next_power_of_2(requests),
            block_size,
            128,
        )
        if built is not None:
            built.add(key)
    return queues[block_size]


@triton.jit
def _index_scores_gemm(
    Q,
    W,
    POOL,
    RAW,
    K_GAMMA,
    INV_FREQ,
    POS,
    QSTART,
    TILE_REQ,
    TILE_ROW,
    SEQ,
    TABLE,
    OUT,
    q_s0: tl.constexpr,
    q_s1: tl.constexpr,
    w_s0: tl.constexpr,
    raw_sb: tl.constexpr,
    raw_sn: tl.constexpr,
    table_s: tl.constexpr,
    PAGE: tl.constexpr,
    NBLOCK: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    ROPE: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    req = tl.load(TILE_REQ + tl.program_id(0))
    if req >= 0:
        end = tl.load(QSTART + req + 1)
        first_row = tl.load(TILE_ROW + tl.program_id(0))
        row = first_row + tl.arange(0, BQ)
        block = tl.program_id(1) * BK + tl.arange(0, BK)
        dim = tl.arange(0, D)
        active = row < end
        pos = tl.load(POS + row, active, 0)
        length = tl.load(SEQ + req)
        max_pos = tl.max(tl.where(active, pos, -1), 0)
        min_pos = tl.min(tl.where(active, pos, 2147483647), 0)
        if tl.program_id(1) * BK * 4 <= max_pos:
            keys = tl.load(
                POOL + (req * NBLOCK + block[None, :]) * D + dim[:, None],
                ((block < NBLOCK) & (block * 4 < length))[None, :],
                0,
            )
            scores = tl.full((BQ, BK), 0, tl.float32)
            # Only one partial group per query; preserve its query-specific mean.
            needs_partial = (tl.program_id(1) * BK <= max_pos // 4) & (
                tl.program_id(1) * BK + BK > min_pos // 4
            )
            partial = tl.full((BQ, D), 0, tl.bfloat16)
            if needs_partial:
                partial = _pool_keys(
                    RAW,
                    TABLE,
                    K_GAMMA,
                    INV_FREQ,
                    req,
                    pos // 4 * 4,
                    pos % 4 + 1,
                    active,
                    length,
                    pos,
                    raw_sb,
                    raw_sn,
                    table_s,
                    PAGE,
                    D,
                    BQ,
                    ROPE,
                    EPS,
                )
            for head in range(H):
                query = tl.load(
                    Q + row[:, None] * q_s0 + head * q_s1 + dim[None, :],
                    active[:, None],
                    0,
                )
                dots = tl.dot(query, keys, out_dtype=tl.float32)
                if needs_partial:
                    partial_dot = tl.sum(
                        query.to(tl.float32) * partial.to(tl.float32), 1
                    )
                    dots = tl.where(
                        (
                            (block[None, :] == pos[:, None] // 4)
                            & (pos[:, None] % 4 != 3)
                        ),
                        partial_dot[:, None],
                        dots,
                    )
                weight = tl.load(W + row * w_s0 + head, active, 0).to(tl.float32)
                weight = (weight * WEIGHT_SCALE).to(tl.bfloat16).to(tl.float32)
                scores += tl.maximum(dots, 0) * weight[:, None]
            scores *= SCALE
            scores = tl.where(
                (block[None, :] * 4 <= pos[:, None]) & (length > 0),
                scores,
                -float("inf"),
            )
        else:
            scores = tl.full((BQ, BK), -float("inf"), tl.float32)
        tl.store(
            OUT + row[:, None] * NBLOCK + block[None, :],
            scores,
            active[:, None] & (block < NBLOCK)[None, :],
        )


@triton.jit(do_not_specialize=["NREQ"])
def _attention_one(
    ROW,
    HEAD,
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
    row, head = ROW, HEAD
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
    _attention_one(
        tl.program_id(0) // HQ,
        tl.program_id(0) % HQ,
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
        q_s0,
        q_s1,
        cache_sb,
        cache_sh,
        cache_sn,
        table_s,
        sink_s0,
        sink_s1,
        NREQ,
        NR,
        D,
        HQ,
        HKV,
        PAGE,
        TOPK,
        WINDOW,
        NSINK,
        BSINK,
        SPARSE,
        B,
        SCALE,
        BYTE_CACHE,
        HAS_SCALE,
    )


@triton.jit(do_not_specialize=["NREQ", "TOTAL"])
def _guarded_attention(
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
    GUARD,
    TOTAL,
):
    if tl.load(GUARD) == 0:
        for index in range(tl.program_id(0), TOTAL, tl.num_programs(0)):
            _attention_one(
                index // HQ,
                index % HQ,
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
                q_s0,
                q_s1,
                cache_sb,
                cache_sh,
                cache_sn,
                table_s,
                sink_s0,
                sink_s1,
                NREQ,
                NR,
                D,
                HQ,
                HKV,
                PAGE,
                TOPK,
                WINDOW,
                NSINK,
                BSINK,
                SPARSE,
                B,
                SCALE,
                BYTE_CACHE,
                HAS_SCALE,
            )


def prepare_index_pool(raw_layer, meta, indexer, max_len, eps, positions=None):
    """Prepare completed groups, reusing BF16 physical-page state when available."""
    if positions is not None and raw_layer.kv_cache.dtype == torch.bfloat16:
        from .pool import cached_index_pool

        return cached_index_pool(raw_layer, meta, indexer, max_len, eps, positions)
    cache = raw_layer.kv_cache
    blocks = triton.cdiv(max_len, 4)
    pooled = torch.empty(
        (meta.seq_lens.shape[0], blocks, indexer.head_dim),
        device=cache.device,
        dtype=torch.bfloat16,
    )
    _prepare_pool[(meta.seq_lens.shape[0], triton.cdiv(blocks, 16))](
        cache,
        meta.block_table,
        meta.seq_lens,
        indexer.k_norm.weight,
        indexer.rotary_emb.inv_freq,
        pooled,
        cache.stride(0),
        cache.stride(2),
        meta.block_table.stride(0),
        cache.shape[2],
        blocks,
        indexer.head_dim,
        16,
        indexer.rope_dim,
        eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return pooled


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
    pooled=None,
    tensor_core=False,
):
    blocks = triton.cdiv(max_len, 4)
    scores = torch.empty(
        (query.shape[0], blocks), dtype=torch.float32, device=query.device
    )
    cache = raw_layer.kv_cache
    if tensor_core and pooled is not None:
        tile_req, tile_row = query_tiles(meta, query.shape[0], 16)
        _index_scores_gemm[(tile_req.shape[0], triton.cdiv(blocks, 64))](
            query,
            weights,
            pooled,
            cache,
            indexer.k_norm.weight,
            indexer.rotary_emb.inv_freq,
            positions,
            meta.query_start_loc,
            tile_req,
            tile_row,
            meta.seq_lens,
            meta.block_table,
            scores,
            query.stride(0),
            query.stride(1),
            weights.stride(0),
            cache.stride(0),
            cache.stride(2),
            meta.block_table.stride(0),
            cache.shape[2],
            blocks,
            indexer.head_dim,
            query.shape[1],
            indexer.rope_dim,
            eps,
            indexer.head_dim**-0.5,
            weight_scale,
            16,
            64,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return scores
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
        pooled if pooled is not None else query,
        pooled is not None,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return scores


@triton.jit
def _swa_prefill(
    Q,
    CACHE,
    SINK,
    POS,
    QSTART,
    TILE_REQ,
    TILE_ROW,
    SEQ,
    TABLE,
    OUT,
    KS,
    VS,
    FP8: tl.constexpr,
    q_s0: tl.constexpr,
    q_s1: tl.constexpr,
    cb: tl.constexpr,
    ch: tl.constexpr,
    cn: tl.constexpr,
    tb: tl.constexpr,
    ss0: tl.constexpr,
    ss1: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    NSINK: tl.constexpr,
    WINDOW: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
):
    req, head = tl.load(TILE_REQ + tl.program_id(0)), tl.program_id(1)
    if req >= 0:
        begin = tl.load(TILE_ROW + tl.program_id(0))
        end = tl.load(QSTART + req + 1)
        row = begin + tl.arange(0, BQ)
        validq = row < end
        pos = tl.load(POS + row, validq, 0)
        d = tl.arange(0, D)
        kvh = head // (HQ // HKV)
        query = tl.load(
            Q + row[:, None] * q_s0 + head * q_s1 + d[None, :], validq[:, None], 0
        )
        length = tl.load(SEQ + req)
        first_pos = tl.load(POS + begin)
        first_k = tl.maximum(0, first_pos - WINDOW)
        last_k = tl.minimum(length, first_pos + BQ)
        maximum = tl.full((BQ,), -float("inf"), tl.float32)
        denominator = tl.full((BQ,), 0, tl.float32)
        if NSINK > 0:
            si = tl.arange(0, BS)
            sk = tl.load(
                SINK + si[None, :] * ss0 + kvh * ss1 + d[:, None],
                (si < NSINK)[None, :],
                0,
            )
            sink_score = tl.dot(query, sk, out_dtype=tl.float32) * (D**-0.5)
            sink_score = tl.where((si < NSINK)[None, :], sink_score, -float("inf"))
            maximum = tl.max(sink_score, 1)
            denominator = tl.sum(tl.exp(sink_score - maximum[:, None]), 1)
        for tile_k in range(tl.cdiv(last_k - first_k, BK)):
            token = first_k + tile_k * BK + tl.arange(0, BK)
            page = tl.load(TABLE + req * tb + token // PAGE, token < length, 0).to(
                tl.int64
            )
            address = (
                page[None, :] * cb
                + kvh * ch
                + (token % PAGE)[None, :] * cn
                + d[:, None]
            )
            key = decode_kv(
                tl.load(CACHE + address, (token < length)[None, :], 0), KS, FP8
            )
            score = tl.dot(query, key, out_dtype=tl.float32) * (D**-0.5)
            visible = (
                validq[:, None]
                & (token[None, :] < length)
                & (token[None, :] <= pos[:, None])
                & (token[None, :] >= pos[:, None] - WINDOW)
            )
            score = tl.where(visible, score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            alpha = tl.exp(maximum - new_max)
            denominator = denominator * alpha + tl.sum(
                tl.exp(score - new_max[:, None]), 1
            )
            maximum = new_max
        lse = maximum + tl.log(denominator)
        acc = tl.full((BQ, D), 0, tl.float32)
        for tile_k in range(tl.cdiv(last_k - first_k, BK)):
            token = first_k + tile_k * BK + tl.arange(0, BK)
            page = tl.load(TABLE + req * tb + token // PAGE, token < length, 0).to(
                tl.int64
            )
            address = (
                page[None, :] * cb
                + kvh * ch
                + (token % PAGE)[None, :] * cn
                + d[:, None]
            )
            key = decode_kv(
                tl.load(CACHE + address, (token < length)[None, :], 0), KS, FP8
            )
            value = tl.load(
                CACHE
                + page[:, None] * cb
                + kvh * ch
                + (token % PAGE)[:, None] * cn
                + D
                + d[None, :],
                (token < length)[:, None],
                0,
            )
            value = decode_kv(value, VS, FP8)
            score = tl.dot(query, key, out_dtype=tl.float32) * (D**-0.5)
            visible = (
                validq[:, None]
                & (token[None, :] < length)
                & (token[None, :] <= pos[:, None])
                & (token[None, :] >= pos[:, None] - WINDOW)
            )
            probability = tl.where(visible, tl.exp(score - lse[:, None]), 0).to(
                tl.bfloat16
            )
            acc = tl.dot(probability, value, acc)
        tl.store(
            OUT + row[:, None] * HQ * D + head * D + d[None, :], acc, validq[:, None]
        )


def swa_prefill(
    query,
    cache,
    meta,
    positions,
    output,
    *,
    sink,
    window,
    block_query=None,
    block_key=64,
    k_scale=None,
    v_scale=None,
):
    cache = validate_cache(cache, k_scale, v_scale)
    if block_query is None:
        # H20 crossover measurements favor 64 rows from 2048 tokens onward.
        # Small graph decode tiles remain explicitly selected by their callers.
        block_query = 64 if query.shape[0] >= 2048 else 32
    tile_req, tile_row = query_tiles(meta, query.shape[0], block_query)
    _swa_prefill[(tile_req.shape[0], query.shape[1])](
        query,
        cache,
        sink if sink is not None else query,
        positions,
        meta.query_start_loc,
        tile_req,
        tile_row,
        meta.seq_lens,
        meta.block_table,
        output,
        k_scale if k_scale is not None else query,
        v_scale if v_scale is not None else query,
        cache.dtype != torch.bfloat16,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        meta.block_table.stride(0),
        sink.stride(0) if sink is not None else 0,
        sink.stride(1) if sink is not None else 0,
        cache.shape[2],
        query.shape[2],
        query.shape[1],
        cache.shape[1],
        sink.shape[0] if sink is not None else 0,
        window,
        block_query,
        block_key,
        max(16, triton.next_power_of_2(sink.shape[0])) if sink is not None else 16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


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
    guard=None,
):
    sparse = selected is not None
    dim = query.shape[2]
    total = query.shape[0] * query.shape[1]
    kernel = _attention if guard is None else _guarded_attention
    grid = total if guard is None else min(256, total)
    guarded_args = {} if guard is None else {"GUARD": guard, "TOTAL": total}
    kernel[(grid,)](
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
        **guarded_args,
    )
    return output
