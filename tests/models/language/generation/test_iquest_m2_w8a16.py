# SPDX-License-Identifier: Apache-2.0
"""Guard the weight-only export contract, especially independent fused scales."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.quantization.quant_tool import QuantToolConfig
from vllm.model_executor.models.utils import WeightsMapper


def make_config(names):
    return {
        "quant_method": "quant_tool",
        "quant_algo": "MIXED_PRECISION",
        "activation_quantization": False,
        "kv_cache_quant_algo": None,
        "quantized_layers": {
            name: {
                "quant_algo": "W8A16_FP8",
                "scale_granularity": "tensor",
                "scale_dtype": "float32",
                "native_layout": True,
                "weight_name": name + ".weight",
                "weight_scale": name + ".weight_scale",
            }
            for name in names
        },
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("quant_algo", "W8A8_FP8"),
        ("scale_granularity", "block"),
        ("scale_dtype", "bfloat16"),
        ("native_layout", False),
        ("weight_scale", "another.weight_scale"),
    ],
)
def test_reject_other_weight_recipes(field, value):
    config = make_config(["model.proj"])
    config["quantized_layers"]["model.proj"][field] = value
    with pytest.raises(ValueError):
        QuantToolConfig.from_config(config)


def test_reject_activation_quantization():
    config = make_config(["model.proj"])
    config["activation_quantization"] = True
    with pytest.raises(ValueError, match="disable activation"):
        QuantToolConfig.from_config(config)


def test_native_weight_only_scheme_and_bf16_exclusion():
    config = QuantToolConfig.from_config(make_config(["model.proj"]))
    assert config.get_name() == "quant_tool"
    assert config.activation_scheme is None
    assert config.target_scheme_map["model.proj"]["input_activations"] is None
    assert config.is_layer_quantized("model.proj")
    assert not config.is_layer_quantized("model.indexer.idx_q")


def test_partial_fused_quantization_fails_before_weight_cast():
    config = QuantToolConfig.from_config(make_config(["model.gate_proj"]))
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    layer = object.__new__(MergedColumnParallelLinear)
    with pytest.raises(ValueError, match="Mixed FP8/BF16"):
        config.get_quant_method(layer, "model.gate_up_proj")


def test_mtp_targets_map_independently_from_main_model():
    main = "model.layers.0.self_attn.q_proj"
    draft = "model.mtp.layers.0.model_layer.self_attn.q_proj"
    config = QuantToolConfig.from_config(
        make_config([main, draft, "model.mtp.layers.0.eh_proj"])
    )
    config.apply_vllm_mapper(
        WeightsMapper(
            orig_to_new_prefix={
                "model.mtp.layers.0.model_layer.": "layers.88.",
                "model.mtp.layers.0.": "",
            }
        )
    )
    assert set(config.target_scheme_map) == {
        main,
        "layers.88.self_attn.q_proj",
        "eh_proj",
    }


def test_partial_routed_expert_precision_is_rejected():
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = SimpleNamespace(num_experts=2)
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    config = QuantToolConfig.from_config(
        make_config(["model.layers.1.mlp.experts.0.gate_proj"])
    )
    with pytest.raises(ValueError, match="All routed expert"):
        config.get_quant_method(layer, "model.layers.1.mlp.experts.routed_experts")


@pytest.mark.parametrize(
    "requested,selected", [("auto", "marlin"), ("humming", "humming")]
)
def test_weight_only_auto_backend_keeps_a16_and_does_not_mutate_global_config(
    monkeypatch, requested, selected
):
    from dataclasses import dataclass

    from vllm.model_executor.layers.quantization import quant_tool

    @dataclass
    class Config:
        moe_backend: str

    original = Config(requested)
    received = []

    def select(config, weight_key, activation_key):
        received.append((config.moe_backend, activation_key))
        return "backend", None

    monkeypatch.setattr(quant_tool, "select_fp8_moe_backend", select)
    config = QuantToolConfig.from_config(make_config(["model.proj"]))
    quant_tool.QuantToolW8A16Fp8MoEMethod(config, SimpleNamespace(moe_config=original))
    assert received == [(selected, None)]
    assert original.moe_backend == requested
