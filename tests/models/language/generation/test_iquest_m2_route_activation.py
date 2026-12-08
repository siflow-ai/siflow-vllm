# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize("tokens", [32, 2048])
def test_local_situ_preserves_valid_routes_exactly(rank, tokens):
    if not hasattr(torch.ops._C, "situ_and_mul_local"):
        pytest.skip("Requires the local-route SiTU CUDA operator")
    torch.manual_seed(912)
    dim, topk = 1536, 12
    value = torch.randn(tokens * topk, 2 * dim, device="cuda", dtype=torch.bfloat16) * 3
    ids = torch.randint(512, (tokens, topk), device="cuda", dtype=torch.int32)
    mapping = torch.full((512,), -1, device="cuda", dtype=torch.int32)
    mapping[rank * 64 : (rank + 1) * 64] = torch.arange(
        64, device="cuda", dtype=torch.int32
    )
    valid = mapping[ids.flatten().long()] >= 0
    expected = torch.empty(tokens * topk, dim, device="cuda", dtype=torch.bfloat16)
    torch.ops._C.situ_and_mul(expected, value, 4.0, 25.0)
    actual = torch.full_like(expected, 123)
    config = ApplyMoEActivationConfig(
        activation_situ_beta=4.0, activation_situ_linear_beta=25.0
    )
    apply_moe_activation(
        MoEActivation.SITU,
        actual,
        value,
        activation_config=config,
        topk_ids=ids,
        expert_map=mapping,
    )
    assert torch.equal(actual[valid], expected[valid])
    assert bool((actual[~valid] == 123).all())
    # Route validity is read on replay, rather than frozen during capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply_moe_activation(
            MoEActivation.SITU,
            actual,
            value,
            activation_config=config,
            topk_ids=ids,
            expert_map=mapping,
        )
    ids.fill_(rank * 64)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "dtype,ids_dtype", [(torch.float32, torch.int32), (torch.bfloat16, torch.int64)]
)
def test_situ_keeps_existing_dtype_fallback(dtype, ids_dtype):
    value = torch.randn(16, 256, device="cuda", dtype=dtype)
    expected = torch.empty(16, 128, device="cuda", dtype=dtype)
    actual = torch.empty_like(expected)
    torch.ops._C.situ_and_mul(expected, value, 4.0, 25.0)
    config = ApplyMoEActivationConfig(
        activation_situ_beta=4.0, activation_situ_linear_beta=25.0
    )
    apply_moe_activation(
        MoEActivation.SITU,
        actual,
        value,
        activation_config=config,
        topk_ids=torch.zeros(16, device="cuda", dtype=ids_dtype),
        expert_map=torch.tensor([-1], device="cuda", dtype=torch.int32),
    )
    assert torch.equal(actual, expected)
