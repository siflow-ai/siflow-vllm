# SPDX-License-Identifier: Apache-2.0
"""Paged Sparse prefill retaining all FP32 probability bits across BF16 triplets.

Power-of-two rescaling keeps the triplets and cache operands normal for MMA.
Three BF16 products recover the FP32 P contribution with FP32 accumulation.
A GPU domain guard dispatches extreme inputs to the existing FP32 kernel;
there is no host synchronization, activation quantization, or TF32 arithmetic.
"""

import torch

from vllm.models.iquest_m2.decode import _request_row, attend
from vllm.models.iquest_m2.flashinfer_sparse import _correct
from vllm.triton_utils import tl, triton

from .kv_cache import CACHE_DTYPES, decode_kv, validate_cache

MIN_QUERY_TOKENS = 256


def supports_tensor_core_prefill(query, cache):
    return (
        query.shape[0] >= MIN_QUERY_TOKENS
        and query.dtype == torch.bfloat16
        and cache.dtype in CACHE_DTYPES
        and query.is_contiguous()
        and cache.is_contiguous()
        and cache.shape[1] == 1
        and query.shape[1] <= 16
        and query.shape[2] in (16, 32, 64, 128)
    )


@triton.jit(do_not_specialize=["N"])
def _bounds_query(Q, FLAG, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    bits = tl.load(Q + i, i < N, 0).to(tl.uint32) & 32767
    if tl.sum(((i < N) & (bits > 19328)).to(tl.int32), 0) > 0:
        tl.atomic_and(FLAG, 0)


@triton.jit
def _bounds_cache(
    CACHE,
    TABLE,
    SEQ,
    FLAG,
    KS,
    VS,
    FP8: tl.constexpr,
    CS: tl.constexpr,
    CN: tl.constexpr,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    req = tl.program_id(0)
    begin = tl.program_id(1) * B
    length = tl.load(SEQ + req)
    if begin < length:
        token = begin + tl.arange(0, B)
        d = tl.arange(0, 2 * D)
        page = tl.load(TABLE + req * TS + token // PAGE, token < length, 0)
        raw = tl.load(
            CACHE
            + page[:, None].to(tl.int64) * CS
            + (token % PAGE)[:, None] * CN
            + d[None, :],
            (token < length)[:, None],
            0,
        )
        if FP8:
            raw = decode_kv(raw, tl.where(d[None, :] < D, KS, VS), True)
            bits = raw.to(tl.uint16, bitcast=True).to(tl.uint32) & 32767
        else:
            bits = raw.to(tl.uint32) & 32767
        limit = tl.where(d < D, 19328, 22400)
        if tl.sum(tl.sum((bits > limit[None, :]).to(tl.int32), 1), 0) > 0:
            tl.atomic_and(FLAG, 0)


def check_domain(query, cache, meta, k_scale=None, v_scale=None):
    # Q/K <=2**24, V <=2**48 keep every scaled product safely in FP32.
    # Byte comparisons include infinities and NaNs, without any host sync.
    flag = torch.ones(1, device=query.device, dtype=torch.int32)
    _bounds_query[(triton.cdiv(query.numel(), 4096),)](
        query.view(torch.uint16), flag, query.numel(), 4096, num_warps=4
    )
    _bounds_cache[(meta.seq_lens.shape[0], max(1, triton.cdiv(meta.max_seq_len, 128)))](
        cache.view(torch.uint16) if cache.dtype == torch.bfloat16 else cache,
        meta.block_table,
        meta.seq_lens,
        flag,
        k_scale if k_scale is not None else query,
        v_scale if v_scale is not None else query,
        cache.dtype != torch.bfloat16,
        cache.stride(0),
        cache.stride(2),
        meta.block_table.stride(0),
        cache.shape[2],
        query.shape[-1],
        128,
        num_warps=8,
    )
    return flag


@triton.jit
def _scale32(x):
    return x * 4294967296.0


@triton.jit
def _unscale(x, SHIFT: tl.constexpr):
    return x * (2.0**-SHIFT)


@triton.jit
def _triplet(p):
    scaled = _scale32(p)
    hi = scaled.to(tl.bfloat16)
    residual = scaled - hi.to(tl.float32)
    mid = residual.to(tl.bfloat16)
    lo = (residual - mid.to(tl.float32)).to(tl.bfloat16)
    return hi, mid, lo


@triton.jit(do_not_specialize=["NREQ"])
def _tensor_core(
    Q,
    CACHE,
    IDS,
    POS,
    QSTART,
    SEQ,
    TABLE,
    VALUE,
    LSE,
    FLAG,
    KS,
    VS,
    FP8: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    CS: tl.constexpr,
    CN: tl.constexpr,
    TS: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TOP: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    if tl.load(FLAG) != 0:
        row = tl.program_id(0)
        head = tl.arange(0, BH)
        dim = tl.arange(0, D)
        lane = tl.arange(0, BK)
        req, active = _request_row(QSTART, row, NREQ, NR)
        pos = tl.load(POS + row)
        length = tl.load(SEQ + req)
        q = tl.load(
            Q + row * QS + head[:, None] * QH + dim[None, :], (head < HQ)[:, None], 0
        )
        q = _scale32(q.to(tl.float32)).to(tl.bfloat16)
        maximum = tl.full((BH,), -float("inf"), tl.float32)
        den = tl.full((BH,), 0, tl.float32)
        acc = tl.full((BH, D), 0, tl.float32)
        for chunk in range(tl.cdiv(TOP, BK)):
            slot = chunk * BK + lane
            token = tl.load(IDS + row * TOP + slot, slot < TOP, 0)
            valid = (
                active & (slot < TOP) & (token >= 0) & (token <= pos) & (token < length)
            )
            physical = tl.load(TABLE + req * TS + token // PAGE, valid, 0)
            base = physical.to(tl.int64) * CS + (token % PAGE) * CN
            k = tl.load(CACHE + base[None, :] + dim[:, None], valid[None, :], 0)
            v = tl.load(CACHE + base[:, None] + D + dim[None, :], valid[:, None], 0)
            k = decode_kv(k, KS, FP8)
            v = decode_kv(v, VS, FP8)
            k = _scale32(k.to(tl.float32)).to(tl.bfloat16)
            v = _scale32(v.to(tl.float32)).to(tl.bfloat16)
            score = _unscale(tl.dot(q, k, out_dtype=tl.float32), 64) * (D**-0.5)
            real = valid[None, :] & (head < HQ)[:, None]
            score = tl.where(real, score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            alpha = tl.where(new_max != -float("inf"), tl.exp(maximum - new_max), 0)
            p = tl.where(real, tl.exp(score - new_max[:, None]), 0)
            hi, mid, lo = _triplet(p)
            tile = tl.dot(hi, v, out_dtype=tl.float32)
            tile = tile + tl.dot(mid, v, out_dtype=tl.float32)
            tile = tile + tl.dot(lo, v, out_dtype=tl.float32)
            tile = _unscale(tile, 64)
            acc = acc * alpha[:, None] + tile
            den = den * alpha + tl.sum(p, 1)
            maximum = new_max
        out = tl.where(
            (den > 0)[:, None], tl.div_rn(acc, tl.where(den > 0, den, 1)[:, None]), 0
        )
        lse = tl.where(
            den > 0, maximum * 1.4426950408889634 + tl.log2(den), -float("inf")
        )
        tl.store(
            VALUE + (row * HQ + head[:, None]) * D + dim[None, :],
            out,
            (head < HQ)[:, None],
        )
        tl.store(LSE + row * HQ + head, lse, head < HQ)
    else:
        row = tl.program_id(0)
        head = tl.arange(0, BH)
        dim = tl.arange(0, D)
        tl.store(
            VALUE + (row * HQ + head[:, None]) * D + dim[None, :],
            0,
            (head < HQ)[:, None],
        )
        tl.store(LSE + row * HQ + head, -float("inf"), head < HQ)


def tensor_core_prefill(
    query,
    cache,
    meta,
    positions,
    output,
    *,
    sink,
    selected,
    block_k=128,
    warps=4,
    stages=3,
    k_scale=None,
    v_scale=None,
):
    cache = validate_cache(cache, k_scale, v_scale)
    assert (
        query.dtype == torch.bfloat16
        and cache.dtype in CACHE_DTYPES
        and cache.shape[1] == 1
    )
    n, h, d = query.shape
    if n == 0:
        return output
    flag = check_domain(query, cache, meta, k_scale, v_scale)
    values = torch.empty(n, h, d, device=query.device, dtype=torch.float32)
    lse = torch.empty(n, h, device=query.device, dtype=torch.float32)
    _tensor_core[(n,)](
        query,
        cache,
        selected,
        positions,
        meta.query_start_loc,
        meta.seq_lens,
        meta.block_table,
        values,
        lse,
        flag,
        k_scale if k_scale is not None else query,
        v_scale if v_scale is not None else query,
        cache.dtype != torch.bfloat16,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        cache.stride(2),
        meta.block_table.stride(0),
        meta.query_start_loc.shape[0] - 1,
        triton.next_power_of_2(meta.query_start_loc.shape[0] - 1),
        h,
        d,
        cache.shape[2],
        selected.shape[1],
        16,
        block_k,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    _correct[(n, h)](
        query,
        sink if sink is not None else query,
        values,
        lse,
        output,
        h,
        d,
        query.stride(0),
        query.stride(1),
        sink.shape[0] if sink is not None else 0,
        sink.stride(0) if sink is not None else 0,
        sink.stride(1) if sink is not None else 0,
        triton.next_power_of_2(sink.shape[0]) if sink is not None else 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    attend(
        query,
        cache,
        meta,
        positions,
        output,
        sink=sink,
        window=None,
        selected=selected,
        block_tokens=128,
        guard=flag,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    return output
