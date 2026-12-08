# SPDX-License-Identifier: Apache-2.0
"""Fuse M2 norm/residual traffic while preserving exported rounding points."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _pair(
    X,
    W,
    F32,
    BF16,
    D: tl.constexpr,
    B: tl.constexpr,
    SX: tl.constexpr,
    EPS: tl.constexpr,
    ZERO: tl.constexpr,
    KEEP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    x = tl.load(X + row * SX + col, col < D, 0).to(tl.float32)
    weight = tl.load(W + col, col < D, 0).to(tl.float32) + ZERO
    value = (x * tl.rsqrt(tl.sum(x * x, 0) / D + EPS)) * weight
    if not KEEP:
        value = value.to(W.dtype.element_ty).to(tl.float32)
    tl.store(F32 + row * D + col, value, col < D)
    tl.store(BF16 + row * D + col, value, col < D)


def norm_attention_inputs(x, norm, attention_dtype):
    assert x.ndim == 2 and x.stride(-1) == 1
    residual = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    attention = torch.empty(x.shape, device=x.device, dtype=attention_dtype)
    _pair[(x.shape[0],)](
        x,
        norm.weight,
        residual,
        attention,
        x.shape[1],
        triton.next_power_of_2(x.shape[1]),
        x.stride(0),
        norm.eps,
        norm.zero_centered,
        norm.keep_fp32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return residual, attention


@triton.jit
def _post_pre(
    A,
    RES,
    WP,
    WM,
    XOUT,
    NORMOUT,
    D: tl.constexpr,
    B: tl.constexpr,
    SA: tl.constexpr,
    SR: tl.constexpr,
    EPSA: tl.constexpr,
    EPSM: tl.constexpr,
    ZA: tl.constexpr,
    ZM: tl.constexpr,
    KEEP: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    value = tl.load(A + row * SA + col, col < D, 0).to(tl.float32)
    wp = tl.load(WP + col, col < D, 0).to(tl.float32) + ZA
    post = (value * tl.rsqrt(tl.sum(value * value, 0) / D + EPSA)) * wp
    if not KEEP:
        post = post.to(WP.dtype.element_ty).to(tl.float32)
    post = post * SCALE
    if not KEEP:
        post = post.to(WP.dtype.element_ty).to(tl.float32)
    residual = tl.load(RES + row * SR + col, col < D, 0).to(tl.float32)
    x = residual + post
    # Mask padded columns again before the second reduction.
    x = tl.where(col < D, x, 0.0)
    wm = tl.load(WM + col, col < D, 0).to(tl.float32) + ZM
    normalized = (x * tl.rsqrt(tl.sum(x * x, 0) / D + EPSM)) * wm
    tl.store(XOUT + row * D + col, x, col < D)
    tl.store(NORMOUT + row * D + col, normalized, col < D)


def post_attention_and_mlp_input(a, residual, post, pre, scale):
    assert not pre.keep_fp32
    x = torch.empty(a.shape, device=a.device, dtype=torch.float32)
    normalized = torch.empty(a.shape, device=a.device, dtype=pre.weight.dtype)
    _post_pre[(a.shape[0],)](
        a,
        residual,
        post.weight,
        pre.weight,
        x,
        normalized,
        a.shape[1],
        triton.next_power_of_2(a.shape[1]),
        a.stride(0),
        residual.stride(0),
        post.eps,
        pre.eps,
        post.zero_centered,
        pre.zero_centered,
        post.keep_fp32,
        scale,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return x, normalized


@triton.jit
def _finish(
    Y,
    SHARED,
    RES,
    W,
    OUT,
    D: tl.constexpr,
    B: tl.constexpr,
    SY: tl.constexpr,
    SR: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    SHARED_SCALE: tl.constexpr,
    EPS: tl.constexpr,
    ZERO: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    value = tl.load(Y + row * SY + col, col < D, 0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(SHARED + row * D + col, col < D, 0).to(tl.float32)
        shared = (shared * SHARED_SCALE).to(Y.dtype.element_ty).to(tl.float32)
        value = (value + shared).to(Y.dtype.element_ty).to(tl.float32)
    if HAS_NORM:
        weight = tl.load(W + col, col < D, 0).to(tl.float32) + ZERO
        value = (value * tl.rsqrt(tl.sum(value * value, 0) / D + EPS)) * weight
        value = value.to(W.dtype.element_ty).to(tl.float32)
        scaled = (value * SCALE).to(W.dtype.element_ty).to(tl.float32)
    else:
        scaled = (value * SCALE).to(Y.dtype.element_ty).to(tl.float32)
    residual = tl.load(RES + row * SR + col, col < D, 0).to(tl.float32)
    tl.store(OUT + row * D + col, residual + scaled, col < D)


def scaled_residual(y, residual, scale, norm=None, *, shared=None, shared_scale=1.0):
    assert norm is None or not norm.keep_fp32
    assert shared is None or (shared.is_contiguous() and shared.shape == y.shape)
    out = torch.empty(y.shape, device=y.device, dtype=torch.float32)
    _finish[(y.shape[0],)](
        y,
        shared if shared is not None else y,
        residual,
        norm.weight if norm is not None else y,
        out,
        y.shape[1],
        triton.next_power_of_2(y.shape[1]),
        y.stride(0),
        residual.stride(0),
        norm is not None,
        shared is not None,
        shared_scale,
        norm.eps if norm is not None else 0.0,
        norm.zero_centered if norm is not None else False,
        scale,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
