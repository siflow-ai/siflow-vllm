# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_fused_mxfp8_dequant_all_payloads_and_exponents():
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )
    from vllm.models.iquest_m2.hybrid import dequantize

    payload = (
        torch.arange(256, device="cuda", dtype=torch.uint8)[None]
        .expand(256, -1)
        .contiguous()
    )
    weight = payload.view(torch.float8_e4m3fn)
    scales = (
        torch.arange(256, device="cuda", dtype=torch.uint8)[:, None]
        .expand(-1, 8)
        .contiguous()
    )
    expected = dequant_mxfp8_to_bf16(weight, scales)
    actual = dequantize(weight, scales)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    finite = torch.isfinite(expected)
    assert torch.equal(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
    )


@pytest.mark.parametrize("bias", [False, True])
def test_hybrid_linear_preserves_both_native_backends(bias):
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.models.iquest_m2.hybrid import M2HybridLinear, dequantize

    torch.manual_seed(519)
    layer = torch.nn.Module()
    layer.input_size_per_partition = 256
    layer.output_size_per_partition = 128
    layer.weight = torch.nn.Parameter(
        (torch.randn(128, 256, device="cuda") * 8).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.full((128, 8), 118, device="cuda", dtype=torch.uint8), requires_grad=False
    )
    layer.bias = (
        torch.nn.Parameter(
            torch.randn(128, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        if bias
        else None
    )
    weight = dequantize(layer.weight, layer.weight_scale)
    original_bias = layer.bias.clone() if bias else None
    kernel = M2HybridLinear(Mxfp8LinearLayerConfig((128, 256)))
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        kernel.process_weights_after_loading(layer)
    finally:
        torch.set_default_dtype(old_dtype)
    for rows in [16, 1024]:
        x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
        # The default path uses the exact expanded checkpoint weights even
        # for decode. Explicitly exercise the retained Marlin fallback too.
        expected_dense = torch.nn.functional.linear(x, weight, original_bias)
        assert torch.equal(kernel.apply_weights(layer, x, layer.bias), expected_dense)
        kernel.prefill_min_tokens = 1024
        actual = kernel.apply_weights(layer, x, layer.bias)
        kernel.prefill_min_tokens = 0
        if rows < 1024:
            expected = MarlinMxfp8LinearKernel.apply_weights(
                kernel, layer, x, layer.bias
            )
            assert torch.equal(actual, expected)
        else:
            expected = torch.nn.functional.linear(x, weight, original_bias)
            assert torch.equal(actual, expected)


def test_hybrid_moe_keeps_original_fp8_and_routes_to_native_kernels(tmp_path, request):
    from types import SimpleNamespace

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.models.iquest_m2.hybrid import M2HybridMoE, dequantize

    context = set_current_vllm_config(VllmConfig())
    context.__enter__()
    request.addfinalizer(lambda: context.__exit__(None, None, None))
    init_distributed_environment(1, 0, "file://" + str(tmp_path / "distributed"), 0)
    request.addfinalizer(cleanup_dist_env_and_memory)
    initialize_model_parallel(1)
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    init_workspace_manager(torch.device("cuda"))
    request.addfinalizer(reset_workspace_manager)
    torch.manual_seed(120)
    dim, inter, local, total, topk = 128, 128, 8, 16, 2
    config = FusedMoEConfig(
        num_experts=total,
        experts_per_token=topk,
        hidden_dim=dim,
        intermediate_size=inter,
        num_local_experts=local,
        num_logical_experts=total,
        activation=MoEActivation.SITU,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend="marlin",
        max_num_tokens=2048,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    M2HybridMoE.prefill_min_tokens = 1024
    request.addfinalizer(lambda: setattr(M2HybridMoE, "prefill_min_tokens", 16384))
    method = M2HybridMoE(SimpleNamespace(is_checkpoint_mxfp8_serialized=True), config)
    layer = torch.nn.Module()
    layer.hidden_size = dim
    layer.intermediate_size_per_partition = inter
    layer.activation = MoEActivation.SITU
    layer.global_num_experts = total
    layer.apply_router_weight_on_input = False
    layer._expert_routing_tables = lambda: None
    layer.expert_map = torch.arange(total, device="cuda", dtype=torch.int32)
    layer.expert_map[local:] = -1
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            method.create_weights(layer, local, dim, inter, torch.bfloat16)
        for name in ["w13_weight", "w2_weight"]:
            param = getattr(layer, name)
            param.data.copy_(
                (torch.randn(param.shape, device="cuda", dtype=torch.float32) * 8).to(
                    torch.float8_e4m3fn
                )
            )
        for name in ["w13_weight_scale", "w2_weight_scale"]:
            getattr(layer, name).data.fill_(118)
        before = layer.w13_weight.detach().clone()
        method.process_weights_after_loading(layer)
        method.process_weights_after_loading(layer)
    finally:
        torch.set_default_dtype(old_dtype)
    assert layer.m2_raw_w13_weight.dtype == torch.float8_e4m3fn
    assert torch.equal(
        layer.m2_raw_w13_weight.view(torch.uint8), before.view(torch.uint8)
    )
    w13 = dequantize(layer.m2_raw_w13_weight, layer.m2_raw_w13_weight_scale)
    w2 = dequantize(layer.m2_raw_w2_weight, layer.m2_raw_w2_weight_scale)
    for rows in [16, 2048]:
        x = torch.randn(rows, dim, device="cuda", dtype=torch.bfloat16)
        ids = torch.rand(rows, total, device="cuda").topk(topk, -1).indices.int()
        weights = torch.rand(rows, topk, device="cuda", dtype=torch.float32)
        weights /= weights.sum(-1, keepdim=True)
        actual = method.apply(layer, x, weights, ids, None, None)
        expected = method.prefill_kernel.apply(
            x,
            w13,
            w2,
            weights,
            ids,
            activation=layer.activation,
            global_num_experts=total,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=False,
            shared_experts=None,
            shared_experts_input=None,
        )
        torch.testing.assert_close(actual, expected, atol=0.0001, rtol=0.02)


def test_normal_scale_fast_dequant_is_bitexact_and_guarded():
    from vllm.models.iquest_m2.hybrid import _normal_scales, dequantize

    payload = (
        torch.arange(256, device="cuda", dtype=torch.uint8)[None]
        .expand(237, -1)
        .contiguous()
    )
    weight = payload.view(torch.float8_e4m3fn)
    scales = (
        torch.arange(10, 247, device="cuda", dtype=torch.uint8)[:, None]
        .expand(-1, 8)
        .contiguous()
    )
    assert _normal_scales(scales)
    expected = dequantize(weight, scales)
    actual = dequantize(weight, scales, normal_range=True)
    finite = torch.isfinite(expected)
    assert torch.equal(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
    )
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    for extreme in [0, 9, 247, 255]:
        scales[0, 0] = extreme
        assert not _normal_scales(scales)
