# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "field,shards",
    [("w13_weight_scale_inv", ("w1", "w3")), ("w2_weight_scale_inv", ("w2",))],
)
def test_fused_block_scales_preserve_expert_and_gate_up_mapping(
    monkeypatch, field, shards
):
    from vllm.models.iquest_m2 import weights

    monkeypatch.setattr(
        weights, "fused_moe_make_expert_params_mapping", lambda *a, **kw: []
    )
    source = f"model.layers.0.mlp.experts.routed_experts.{field}"
    data = torch.arange(3 * len(shards) * 4 * 2, dtype=torch.float32).reshape(
        3, len(shards) * 4, 2
    )
    param = torch.nn.Parameter(torch.zeros_like(data), requires_grad=False)
    calls = []

    def loader(param, value, name, shard_id, expert_id):
        calls.append((expert_id, shard_id, value.clone()))

    param.weight_loader = loader
    model = SimpleNamespace(named_parameters=lambda: [(source, param)])
    loaded = weights.load_m2_weights(model, [(source, data)], 3)
    assert loaded == {source}
    assert len(calls) == 3 * len(shards)
    for expert, shard, value in calls:
        torch.testing.assert_close(
            value, data[expert].chunk(len(shards), 0)[shards.index(shard)]
        )


@pytest.mark.parametrize(
    "source_dtype,target_dtype",
    [(torch.uint8, torch.float32), (torch.float32, torch.uint8)],
)
def test_exponent_scales_cannot_silently_cast_to_float_scales(
    source_dtype, target_dtype
):
    from vllm.models.iquest_m2.weights import _m2_weight_param

    name = "model.layers.0.self_attn.qkv_proj.weight_scale"
    param = torch.nn.Parameter(torch.zeros(1, dtype=target_dtype), requires_grad=False)
    with pytest.raises(ValueError, match="E8M0 exponent bytes"):
        _m2_weight_param({name: param}, name, name, torch.ones(1, dtype=source_dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_fp8_triton_linear_selection_does_not_fall_back():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticTensorSym,
    )

    config = VllmConfig()
    config.kernel_config.linear_backend = "triton"
    with set_current_vllm_config(config):
        kernel = init_fp8_linear_kernel(
            kFp8DynamicTokenSym,
            kFp8StaticTensorSym,
            torch.bfloat16,
            torch.bfloat16,
            (1024, 3072),
        )
    assert type(kernel).__name__ == "TritonFP8ScaledMMLinearKernel"
