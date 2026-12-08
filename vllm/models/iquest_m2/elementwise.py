# SPDX-License-Identifier: Apache-2.0
"""M2 rounding-preserving CUDA normalization, rotary and sink routing."""

import functools

import torch
from triton.language.extra.cuda import libdevice

from vllm.triton_utils import tl, triton


@triton.jit
def _norm(
    X,
    W,
    Y,
    D: tl.constexpr,
    B: tl.constexpr,
    EPS: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    H: tl.constexpr,
    SY: tl.constexpr,
    ZERO: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    address = (row // H) * SX0 + (row % H) * SX1
    x = tl.load(X + address + col, col < D, 0).to(tl.float32)
    weight = tl.load(W + col, col < D, 0).to(tl.float32) + ZERO
    variance = tl.sum(x * x, 0) / D
    y = (x * tl.rsqrt(variance + EPS)) * weight
    tl.store(Y + row * SY + col, y, col < D)


def rms_norm(x, weight, eps, *, zero_centered, keep_fp32):
    dim = x.shape[-1]
    y = torch.empty(
        x.shape, device=x.device, dtype=torch.float32 if keep_fp32 else weight.dtype
    )
    # M2 normalizes packed Q/K views as well as contiguous hidden states.
    heads = x.shape[1] if x.ndim == 3 else 1
    _norm[(x.numel() // dim,)](
        x,
        weight,
        y,
        dim,
        triton.next_power_of_2(dim),
        eps,
        x.stride(0),
        x.stride(-2),
        heads,
        dim,
        zero_centered,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _rope(
    X,
    POS,
    FREQ,
    Y,
    D: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    SP: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, B)
    half = R // 2
    pair = tl.where(d < half, d + half, d - half)
    x = tl.load(X + row * SX0 + head * SX1 + d, d < D, 0)
    other = tl.load(X + row * SX0 + head * SX1 + pair, (d < R) & (pair < D), 0)
    inverse = tl.load(FREQ + d % half)
    angle = tl.load(POS + row * SP).to(tl.float32) * inverse
    cosine = libdevice.cos(angle).to(x.dtype).to(tl.float32)
    sine = libdevice.sin(angle).to(x.dtype).to(tl.float32)
    rotated = tl.where(d < half, -other.to(tl.float32), other.to(tl.float32))
    first = (x.to(tl.float32) * cosine).to(x.dtype).to(tl.float32)
    second = (rotated * sine).to(x.dtype).to(tl.float32)
    value = tl.where(d < R, first + second, x.to(tl.float32))
    tl.store(Y + (row * H + head) * D + d, value, d < D)


@functools.cache
def _inverse_frequency(dim, theta, device):
    # Constant setup outside graph capture; retain PyTorch's pow rounding.
    return theta ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)


def rotary(x, positions, *, dim, theta):
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _rope[(x.shape[0], x.shape[1])](
        x,
        positions,
        _inverse_frequency(dim, theta, x.device),
        y,
        x.shape[2],
        x.shape[1],
        dim,
        positions.stride(0),
        x.stride(0),
        x.stride(1),
        triton.next_power_of_2(x.shape[2]),
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _router(
    LOGITS,
    WEIGHTS,
    IDS,
    E: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, B)
    scores = tl.load(LOGITS + row * STRIDE + experts, experts < E, -float("inf")).to(
        tl.float32
    )
    # Profiling/graph warmup can feed uninitialized NaN logits. Keep expert
    # indices valid (as torch.topk does), even when probabilities become NaN.
    scores = tl.where(scores != scores, float("inf"), scores)
    available = experts < E
    slots = tl.arange(0, BK)
    selected = tl.full((BK,), -float("inf"), tl.float32)
    for i in range(K):
        value = tl.max(scores, 0)
        index = tl.min(tl.where(available & (scores == value), experts, 2147483647), 0)
        selected = tl.where(slots == i, value, selected)
        tl.store(IDS + row * K + i, index)
        scores = tl.where(experts == index, -float("inf"), scores)
        available = available & (experts != index)
    sink = tl.load(LOGITS + row * STRIDE + E).to(tl.float32)
    maximum = tl.maximum(tl.max(selected, 0), sink)
    numerator = tl.exp(selected - maximum)
    denominator = tl.sum(numerator, 0) + tl.exp(sink - maximum)
    tl.store(WEIGHTS + row * K + slots, numerator / denominator, slots < K)


def router(logits, topk):
    rows, columns = logits.shape
    weights = torch.empty((rows, topk), device=logits.device, dtype=torch.float32)
    indices = torch.empty((rows, topk), device=logits.device, dtype=torch.int32)
    _router[(rows,)](
        logits,
        weights,
        indices,
        columns - 1,
        topk,
        logits.stride(0),
        triton.next_power_of_2(columns - 1),
        triton.next_power_of_2(topk),
        enable_fp_fusion=False,
    )
    return weights, indices
