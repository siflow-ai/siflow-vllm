# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm.models.iquest_m2.ops import M2RMSNorm, attention_reference, m2_router


@pytest.mark.parametrize("keep_fp32", [True, False])
@pytest.mark.parametrize("zero_centered", [True, False])
def test_norm_residual_precision(keep_fp32, zero_centered):
    torch.manual_seed(3)
    norm = M2RMSNorm(
        32, 1e-6, keep_fp32=keep_fp32, zero_centered=zero_centered
    ).bfloat16()
    norm.weight.data.normal_()
    x = torch.randn(7, 32) * 10
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    expected *= norm.weight.float() + int(zero_centered)
    if not keep_fp32:
        expected = expected.bfloat16()
    torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)


def test_router_sink_joins_softmax_after_topk():
    logits = torch.tensor([[3.0, 2.0, -100.0, 4.0]])
    weights, indices = m2_router(None, logits, 2, False)
    torch.testing.assert_close(
        weights, torch.tensor([[3.0, 2.0, 4.0]]).softmax(-1)[:, :2]
    )
    assert indices.tolist() == [[0, 1]]
    assert weights.sum() < 1


def test_swa_inclusive_left_boundary():
    q = torch.zeros(1, 4, 32, dtype=torch.bfloat16)
    k = torch.zeros(514, 2, 32, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    v[0] = 1000  # Must be excluded at position 513 with left distance 512.
    v[1] = 1  # Must be included.
    output = attention_reference(
        q, k, v, positions=torch.tensor([513]), scale=32**-0.5, window=512
    )
    expected = torch.full_like(output, 1 / 513)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_multiple_sink_keys_have_zero_values():
    q = torch.ones(1, 4, 32, dtype=torch.bfloat16)
    k = torch.zeros(1, 2, 32, dtype=torch.bfloat16)
    v = torch.ones_like(k)
    sink = torch.ones(2, 2, 32, dtype=torch.bfloat16)
    output = attention_reference(
        q, k, v, positions=torch.tensor([0]), scale=32**-0.5, sink=sink
    )
    probability = torch.tensor([0.0, 32**0.5, 32**0.5]).softmax(-1)[0]
    torch.testing.assert_close(
        output, torch.full_like(output, probability), rtol=0, atol=0
    )
