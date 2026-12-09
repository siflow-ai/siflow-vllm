# SPDX-License-Identifier: Apache-2.0
"""Native BF16 Indexer projections and fused query normalization/RoPE."""

import torch
from torch import nn
from triton.language.extra.cuda import libdevice

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.triton_utils import tl, triton


@triton.jit
def _query_transform(
    Q,
    W,
    GAMMA,
    FREQ,
    POS,
    OUT,
    WEIGHTS,
    H: tl.constexpr,
    D: tl.constexpr,
    ROPE: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHTED: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    dims = tl.arange(0, D)
    q = tl.load(Q + (row * H + head) * D + dims).to(tl.float32)
    inv = tl.rsqrt(tl.sum(q * q, 0) / D + EPS)
    gamma = tl.load(GAMMA + dims).to(tl.float32)
    q = (q * inv * gamma).to(tl.bfloat16)
    half = ROPE // 2
    paired = tl.where(dims < half, dims + half, dims - half)
    other = tl.gather(q, paired, 0).to(tl.float32)
    other = tl.where(dims < half, -other, other)
    freq = tl.load(FREQ + dims % half, dims < ROPE, 0)
    angle = tl.load(POS + row).to(tl.float32) * freq
    cosine = libdevice.cos(angle).to(tl.bfloat16).to(tl.float32)
    sine = libdevice.sin(angle).to(tl.bfloat16).to(tl.float32)
    first = (q.to(tl.float32) * cosine).to(tl.bfloat16).to(tl.float32)
    second = (other * sine).to(tl.bfloat16).to(tl.float32)
    transformed = (first + second).to(tl.bfloat16)
    q = tl.where(dims < ROPE, transformed, q)
    tl.store(OUT + (row * H + head) * D + dims, q)
    weight = tl.full((), 1.0, tl.float32)
    if WEIGHTED:
        weight = tl.load(W + row * H + head).to(tl.float32) * H**-0.5
    tl.store(WEIGHTS + row * H + head, weight)


def transform_query(q, weights, norm, inv_freq, positions, *, rope_dim, eps):
    result = torch.empty_like(q)
    head_weights = torch.empty(q.shape[:2], dtype=q.dtype, device=q.device)
    _query_transform[(q.shape[0], q.shape[1])](
        q,
        weights if weights is not None else q,
        norm,
        inv_freq,
        positions,
        result,
        head_weights,
        q.shape[1],
        q.shape[2],
        rope_dim,
        eps,
        weights is not None,
        enable_fp_fusion=False,
    )
    return result, head_weights


class M2Indexer(nn.Module):
    def __init__(self, config, prefix, quant_config=None):
        super().__init__()
        if quant_config is not None and quant_config.get_name() != "quant_tool":
            quant_config = None
        self.num_heads = config.isa_indexer_n_heads
        self.head_dim = config.isa_indexer_head_dim
        self.head_aggregation = config.isa_indexer_head_aggregation
        self.rope_dim = int(self.head_dim * config.isa_indexer_rotary_percent)
        self.eps = config.rms_norm_eps
        self.idx_q = ReplicatedLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
            prefix=f"{prefix}.idx_q",
            quant_config=quant_config,
        )
        self.idx_k = ReplicatedLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            prefix=f"{prefix}.idx_k",
            quant_config=quant_config,
        )
        self.idx_w = (
            ReplicatedLinear(
                config.hidden_size,
                self.num_heads,
                bias=False,
                prefix=f"{prefix}.idx_w",
                quant_config=quant_config,
            )
            if self.head_aggregation == "weighted_sum"
            else None
        )
        self.q_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.k_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.rotary_emb = nn.Module()
        inverse = 1.0 / (
            config.isa_indexer_rotary_base
            ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float32) / self.rope_dim)
        )
        self.rotary_emb.register_buffer("inv_freq", inverse, persistent=False)

    def forward(self, hidden, positions):
        raw, _ = self.idx_k(hidden)
        q, _ = self.idx_q(hidden)
        weights = self.idx_w(hidden)[0] if self.idx_w is not None else None
        q, weights = transform_query(
            q.view(-1, self.num_heads, self.head_dim),
            weights,
            self.q_norm.weight,
            self.rotary_emb.inv_freq,
            positions,
            rope_dim=self.rope_dim,
            eps=self.eps,
        )
        return q, weights, raw
