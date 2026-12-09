# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse Q/K normalization and RoPE, preserving FP32 intermediates."""

import functools

import torch
from triton.language.extra.cuda import libdevice

from vllm.models.iquest_m2.elementwise import _inverse_frequency
from vllm.triton_utils import tl, triton


@triton.jit
def _cache(F, C, S, HALF: tl.constexpr, MAX: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, HALF)
    f = tl.load(F + col)
    angle = row[:, None].to(tl.float32) * f[None, :]
    tl.store(
        C + row[:, None] * HALF + col[None, :],
        libdevice.cos(angle),
        (row < MAX)[:, None],
    )
    tl.store(
        S + row[:, None] * HALF + col[None, :],
        libdevice.sin(angle),
        (row < MAX)[:, None],
    )


@functools.cache
def _rope_cache(rope, theta, max_pos, device):
    # Reuse the original FP32 frequencies and libdevice trig implementation.
    # All layers share this immutable cache; no BF16 cosine/sine approximation.
    freq = _inverse_frequency(rope, theta, device)
    c = torch.empty(max_pos, rope // 2, device=device, dtype=torch.float32)
    s = torch.empty_like(c)
    _cache[(triton.cdiv(max_pos, 128),)](
        freq, c, s, rope // 2, max_pos, 128, enable_fp_fusion=False
    )
    return c, s, freq


@triton.jit
def _fused(
    X,
    QW,
    KW,
    POS,
    COS,
    SIN,
    FREQ,
    Q,
    K,
    D: tl.constexpr,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    SX: tl.constexpr,
    SP: tl.constexpr,
    R: tl.constexpr,
    MAX: tl.constexpr,
    EPS: tl.constexpr,
    ZERO: tl.constexpr,
    KEEP: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64)
    row = index // (HQ + HK)
    head = index % (HQ + HK)
    d = tl.arange(0, B)
    qw = tl.where(head < HQ, QW, KW)
    raw = tl.load(X + row * SX + head * D + d, d < D, 0).to(tl.float32)
    w = tl.load(qw + d, d < D, 0).to(tl.float32) + ZERO
    inv = tl.rsqrt(tl.sum(raw * raw, 0) / D + EPS)
    value = (raw * inv) * w
    # The non-FP32 Norm path rounds BEFORE RoPE, as the unfused path does.
    if not KEEP:
        value = value.to(X.dtype.element_ty).to(tl.float32)
    if R > 0:
        half = R // 2
        pair = tl.where(d < half, d + half, d - half)
        other = tl.load(X + row * SX + head * D + pair, d < R, 0).to(tl.float32)
        wp = tl.load(qw + pair, d < R, 0).to(tl.float32) + ZERO
        # Recompute the paired channel with the same FP32 reduction result.
        other = (other * inv) * wp
        if not KEEP:
            other = other.to(X.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + row * SP)
        if (pos >= 0) & (pos < MAX):
            c = tl.load(COS + pos * (R // 2) + d % half)
            s = tl.load(SIN + pos * (R // 2) + d % half)
        else:
            # Preserve profile/padding behavior outside the cached position range.
            angle = pos.to(tl.float32) * tl.load(FREQ + d % half)
            c = libdevice.cos(angle)
            s = libdevice.sin(angle)
        if not KEEP:
            c = c.to(X.dtype.element_ty).to(tl.float32)
            s = s.to(X.dtype.element_ty).to(tl.float32)
        other = tl.where(d < half, -other, other)
        first = value * c
        second = other * s
        if not KEEP:
            first = first.to(X.dtype.element_ty).to(tl.float32)
            second = second.to(X.dtype.element_ty).to(tl.float32)
        value = tl.where(d < R, first + second, value)
    if head < HQ:
        tl.store(Q + (row * HQ + head) * D + d, value, d < D)
    else:
        tl.store(K + (row * HK + head - HQ) * D + d, value, d < D)


def norm_rope(
    packed, positions, qnorm, knorm, heads, kvheads, rope_dim, theta, max_pos
):
    assert packed.dtype == qnorm.weight.dtype == knorm.weight.dtype == torch.bfloat16
    assert (
        qnorm.keep_fp32 == knorm.keep_fp32
        and qnorm.eps == knorm.eps
        and qnorm.zero_centered == knorm.zero_centered
    )
    n = packed.shape[0]
    d = qnorm.weight.numel()
    # Separate contiguous tensors keep the sparse Tensor Core fast path eligible.
    q = torch.empty(n, heads, d, device=packed.device, dtype=torch.bfloat16)
    k = torch.empty(n, kvheads, d, device=packed.device, dtype=torch.bfloat16)
    c, s, f = (
        _rope_cache(rope_dim, theta, max_pos, packed.device)
        if rope_dim
        else (packed, packed, packed)
    )
    _fused[(n * (heads + kvheads),)](
        packed,
        qnorm.weight,
        knorm.weight,
        positions,
        c,
        s,
        f,
        q,
        k,
        d,
        triton.next_power_of_2(d),
        heads,
        kvheads,
        packed.stride(0),
        positions.stride(0),
        rope_dim,
        max_pos,
        qnorm.eps,
        qnorm.zero_centered,
        qnorm.keep_fp32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, k
