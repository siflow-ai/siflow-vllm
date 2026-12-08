# SPDX-License-Identifier: Apache-2.0
"""Portable M2 math, retaining the exported checkpoint's rounding points."""

import torch
from torch import nn


class M2RMSNorm(nn.Module):
    def __init__(self, width, eps, *, zero_centered=False, keep_fp32=False):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(width) if zero_centered else torch.ones(width)
        )
        self.eps = eps
        self.zero_centered = zero_centered
        self.keep_fp32 = keep_fp32

    def forward(self, x):
        if x.is_cuda:
            from .elementwise import rms_norm

            return rms_norm(
                x,
                self.weight,
                self.eps,
                zero_centered=self.zero_centered,
                keep_fp32=self.keep_fp32,
            )
        y = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.eps
        )
        y = y * (self.weight.float() + int(self.zero_centered))
        return y if self.keep_fp32 else y.to(self.weight.dtype)


def apply_rope(x, positions, *, dim, theta):
    if dim == 0:
        return x
    if x.is_cuda:
        from .elementwise import rotary

        return rotary(x, positions, dim=dim, theta=theta)
    freq = theta ** (
        -torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim
    )
    angle = positions.float()[:, None] * freq[None]
    angle = torch.cat((angle, angle), dim=-1)[:, None]
    a = x[..., :dim]
    rotated = torch.cat((-a[..., dim // 2 :], a[..., : dim // 2]), -1)
    # Main Q/K can be FP32 here. Indexer RoPE rounds its cos/sin to BF16.
    result = a * angle.cos().to(a.dtype) + rotated * angle.sin().to(a.dtype)
    return torch.cat((result, x[..., dim:]), -1)


def m2_router(hidden_states, gating_output, topk, renormalize):
    if gating_output.is_cuda:
        from .elementwise import router

        return router(gating_output, topk)
    selected, indices = gating_output[..., :-1].float().topk(topk, dim=-1)
    probabilities = torch.cat((selected, gating_output[..., -1:].float()), -1).softmax(
        -1
    )
    return probabilities[..., :-1].contiguous(), indices.to(torch.int32)


def attention_reference(q, k, v, *, positions, scale, sink=None, window=None):
    """GQA reference; probabilities round to V dtype before PV, as in HF."""
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, 1)
    v = v.repeat_interleave(groups, 1)
    scores = torch.einsum("qhd,khd->qhk", q.float(), k.float()) * scale
    distances = positions[:, None] - torch.arange(k.shape[0], device=q.device)
    mask = distances >= 0
    if window is not None:
        mask &= distances <= window
    scores = scores.masked_fill(~mask[:, None], -torch.inf)
    if sink is not None:
        sink = sink.repeat_interleave(groups, 1)
        sink_scores = torch.einsum("qhd,nhd->qhn", q.float(), sink.float()) * scale
        probabilities = torch.cat((scores, sink_scores), -1).softmax(-1)[
            ..., : scores.shape[-1]
        ]
    else:
        probabilities = scores.softmax(-1)
    probabilities = probabilities.nan_to_num().to(v.dtype)
    return torch.einsum("qhk,khd->qhd", probabilities, v)
