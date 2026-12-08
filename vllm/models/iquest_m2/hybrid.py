# SPDX-License-Identifier: Apache-2.0
"""Exact MXFP8 weight expansion with native CUDA dense and expert backends."""

import torch
import torch.nn.functional as F

from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    make_unquantized_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8FusedMoE
from vllm.triton_utils import tl, triton


@triton.jit
def _dequant(WEIGHT, SCALE, OUT, N: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(WEIGHT + index, index < N, 0.0).to(tl.bfloat16)
    scale = tl.load(SCALE + index // 32, index < N, 127).to(tl.int32)
    bits = value.to(tl.uint16, bitcast=True).to(tl.int32)
    sign = bits & 32768
    old_exp = (bits >> 7) & 255
    mantissa = bits & 127
    exponent = old_exp + scale - 127
    # FP8 times a power of two is exact in BF16 except at the BF16 range
    # boundaries. Integer rounding also preserves BF16 subnormals (no FTZ).
    shift = tl.minimum(8, tl.maximum(1, 1 - exponent))
    full = mantissa + 128
    truncated = full >> shift
    remainder = full & ((1 << shift) - 1)
    halfway = 1 << (shift - 1)
    rounded = truncated + (
        (remainder > halfway) | ((remainder == halfway) & ((truncated & 1) != 0))
    )
    subnormal = tl.where(exponent < -7, 0, rounded)
    result = tl.where(exponent > 0, (exponent << 7) | mantissa, subnormal)
    result = tl.where(exponent >= 255, 32640, result)
    result = sign | result
    result = tl.where(old_exp == 0, sign, result)
    result = tl.where(scale == 255, sign | 32640, result)
    result = tl.where(
        (old_exp == 255) | ((old_exp == 0) & (scale == 255)), 32704, result
    )
    tl.store(OUT + index, result.to(tl.uint16).to(tl.bfloat16, bitcast=True), index < N)


@triton.jit
def _dequant_normal(W, S, OUT, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w = tl.load(W + i, i < N, 0.0).to(tl.float32)
    exp = tl.load(S + i // 32, i < N, 127).to(tl.uint32)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    tl.store(OUT + i, w * scale, i < N)


def _normal_scales(scales):
    # Check once at load, never in the inference/CUDA graph path. E4M3 values
    # times these powers of two remain normal in BF16 (or zero/NaN), so the
    # multiplication is exact and cannot flush a BF16 subnormal to zero.
    low, high = torch.aminmax(scales.view(torch.uint8))
    return low.item() >= 10 and high.item() <= 246


def dequantize(weight, scales, normal_range=False):
    if weight.dtype != torch.float8_e4m3fn or scales.element_size() != 1:
        raise ValueError("Expected MXFP8 E4M3 weights and byte E8M0 scales")
    if not weight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("MXFP8 hybrid GEMMs require contiguous checkpoint tensors")
    if weight.shape[-1] % 32 or scales.numel() != weight.numel() // 32:
        raise ValueError("MXFP8 scales must contain one exponent per 32 weights")
    output = torch.empty_like(weight, dtype=torch.bfloat16)
    if normal_range:
        _dequant_normal[(triton.cdiv(weight.numel(), 4096),)](
            weight,
            scales.view(torch.uint8),
            output,
            weight.numel(),
            4096,
            num_warps=4,
        )
        return output
    _dequant[(triton.cdiv(weight.numel(), 1024),)](
        weight,
        scales.view(torch.uint8),
        output,
        weight.numel(),
        1024,
    )
    return output


class M2HybridLinear(MarlinMxfp8LinearKernel):
    # Native BF16 GEMMs also beat Marlin at decode sizes on H20. Expand the
    # small dense projections once; expert matrices retain their hybrid path.
    prefill_min_tokens = 0

    def process_weights_after_loading(self, layer):
        n, k = layer.weight.shape
        layer.register_buffer("m2_raw_weight", layer.weight.detach(), persistent=False)
        layer.register_buffer(
            "m2_raw_scale",
            layer.weight_scale[:n, : k // 32].contiguous().detach(),
            persistent=False,
        )
        layer.m2_normal_scales = _normal_scales(layer.m2_raw_scale)
        layer.register_buffer(
            "m2_dense_weight",
            dequantize(layer.m2_raw_weight, layer.m2_raw_scale, layer.m2_normal_scales),
            persistent=False,
        )
        if getattr(layer, "bias", None) is not None:
            layer.register_buffer("m2_raw_bias", layer.bias.detach(), persistent=False)
        super().process_weights_after_loading(layer)

    def apply_weights(self, layer, x, bias=None):
        if x.numel() // x.shape[-1] < self.prefill_min_tokens:
            return super().apply_weights(layer, x, bias)
        return F.linear(
            x, layer.m2_dense_weight, layer.m2_raw_bias if bias is not None else None
        )


class M2HybridMoE(ModelOptMxFp8FusedMoE):
    prefill_min_tokens = 16384

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        for name in ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]:
            layer.register_buffer(
                "m2_raw_" + name, getattr(layer, name).detach(), persistent=False
            )
        layer.m2_normal_w13 = _normal_scales(layer.m2_raw_w13_weight_scale)
        layer.m2_normal_w2 = _normal_scales(layer.m2_raw_w2_weight_scale)
        super().process_weights_after_loading(layer)
        self.prefill_kernel = make_unquantized_moe_kernel(
            FusedMoEQuantConfig.make(None),
            self.moe,
            UnquantizedMoeBackend.TRITON,
            TritonExperts,
            routing_tables=layer._expert_routing_tables(),
        )

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        if x.shape[0] < self.prefill_min_tokens:
            return super().apply(
                layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        w13 = dequantize(
            layer.m2_raw_w13_weight, layer.m2_raw_w13_weight_scale, layer.m2_normal_w13
        )
        w2 = dequantize(
            layer.m2_raw_w2_weight, layer.m2_raw_w2_weight_scale, layer.m2_normal_w2
        )
        return self.prefill_kernel.apply(
            x,
            w13,
            w2,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


def install_hybrid_backends(root):
    for layer in root.modules():
        method = getattr(layer, "quant_method", None)
        if (
            isinstance(layer, RoutedExperts)
            and type(method) is ModelOptMxFp8FusedMoE
            and method.mxfp8_backend == Fp8MoeBackend.MARLIN
            and not method.moe.moe_parallel_config.enable_eplb
        ):
            layer._replace_quant_method(M2HybridMoE(method.quant_config, method.moe))
        elif type(getattr(method, "kernel", None)) is MarlinMxfp8LinearKernel:
            method.kernel = M2HybridLinear(method.kernel.config)
