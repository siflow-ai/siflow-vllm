# SPDX-License-Identifier: Apache-2.0
"""Quant-tool per-matrix E4M3 exports, with unquantized A16 activations."""

from dataclasses import replace
from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import select_fp8_moe_backend
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticTensorSym,
)


class QuantToolConfig(CompressedTensorsConfig):
    # The native parameter creator uses this only to decide whether input_scale
    # parameters exist. None means no activation quantization or input_scale.
    activation_scheme = None

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 75

    def get_name(self):
        return "quant_tool"

    @classmethod
    def from_config(cls, config: dict[str, Any]):
        if config.get("quant_algo") != "MIXED_PRECISION":
            raise ValueError("quant_tool requires a MIXED_PRECISION layer map")
        if config.get("activation_quantization") is not False:
            raise ValueError("quant_tool W8A16 must disable activation quantization")
        if config.get("kv_cache_quant_algo") is not None:
            raise ValueError("Load CUDA KV scales independently of weight-only FP8")
        layers = config.get("quantized_layers", {})
        if not layers:
            raise ValueError("quant_tool requires explicit quantized_layers")
        for name, recipe in layers.items():
            if (
                recipe.get("quant_algo") != "W8A16_FP8"
                or recipe.get("scale_granularity") != "tensor"
                or recipe.get("scale_dtype") != "float32"
                or recipe.get("native_layout") is not True
            ):
                raise ValueError(f"Unsupported weight-only FP8 recipe for {name}")
            for field, suffix in (
                ("weight_name", ".weight"),
                ("weight_scale", ".weight_scale"),
            ):
                if field in recipe and recipe[field] != name + suffix:
                    raise ValueError(f"Unsupported {field} alias for {name}")
        # Native CT handles linear weights, TP/fused-shard scale loading and
        # W8A16 kernel selection. No input-activation scheme is synthesized.
        return super().from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
                "quantization_status": "compressed",
                "config_groups": {
                    "weight_only": {
                        "targets": list(layers),
                        "weights": {
                            "num_bits": 8,
                            "type": "float",
                            "strategy": "tensor",
                            "symmetric": True,
                            "dynamic": False,
                        },
                        "input_activations": None,
                    }
                },
                "ignore": [],
                "kv_cache_scheme": None,
            }
        )

    def is_layer_quantized(self, prefix):
        return prefix in self.target_scheme_map

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            base = prefix.removesuffix(".routed_experts")
            names = [
                f"{base}.{expert}.{projection}"
                for expert in range(layer.moe_config.num_experts)
                for projection in (
                    layer.ckpt_gate_proj_name,
                    layer.ckpt_up_proj_name,
                    layer.ckpt_down_proj_name,
                )
            ]
            enabled = [name in self.target_scheme_map for name in names]
            if not any(enabled):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            if not all(enabled):
                raise ValueError(
                    "All routed expert matrices must share W8A16 precision"
                )
            return QuantToolW8A16Fp8MoEMethod(self, layer)
        if isinstance(layer, LinearBase):
            parent, _, leaf = prefix.rpartition(".")
            parts = self.packed_modules_mapping.get(leaf)
            if parts:
                enabled = [f"{parent}.{p}" in self.target_scheme_map for p in parts]
                if any(enabled) and not all(enabled):
                    raise ValueError(
                        "Mixed FP8/BF16 within a fused linear is unsupported"
                    )
        return super().get_quant_method(layer, prefix)


class QuantToolW8A16Fp8MoEMethod(Fp8MoEMethod):
    """Reuse native FP8 parameter loaders and W8A16 experts without requantizing."""

    def __init__(self, quant_config, layer):
        FusedMoEMethodBase.__init__(self, layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = None
        self.block_quant = False
        self.weight_scale_name = "weight_scale"
        self.weight_scale_refine = None
        self.moe_block_shape = None
        # Pin the first supported weight-only path without changing the global
        # oracle priority (Humming's Hopper JIT is not validated for this export).
        backend_config = self.moe
        if backend_config.moe_backend == "auto":
            backend_config = replace(backend_config, moe_backend="marlin")
        self.fp8_backend, self.experts_cls = select_fp8_moe_backend(
            backend_config, kFp8StaticTensorSym, None
        )

    def process_weights_after_loading(self, layer):
        # Preserve the independent gate/up scales. The native W8A8 parent
        # merges them and requantizes weights, which is not this export's recipe.
        self._setup_kernel(
            layer,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            None,
            None,
        )
        assert self.moe_quant_config.quant_dtype is None
