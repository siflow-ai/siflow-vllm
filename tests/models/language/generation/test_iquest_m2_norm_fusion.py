# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _bits_equal(actual, expected):
    assert actual.dtype == expected.dtype
    dtype = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual.view(dtype), expected.view(dtype))


@pytest.mark.parametrize("width", [128, 3072])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("magnitude", [1e-4, 1.0, 100.0])
def test_fused_norms_preserve_rounding(width, keep, zero, magnitude):
    from vllm.models.iquest_m2.fused_norms import (
        norm_attention_inputs,
        post_attention_and_mlp_input,
        scaled_residual,
    )
    from vllm.models.iquest_m2.ops import M2RMSNorm

    torch.manual_seed(923)

    def norm(fp32):
        obj = M2RMSNorm(width, 1e-6, keep_fp32=fp32, zero_centered=zero).to(
            device="cuda", dtype=torch.bfloat16
        )
        with torch.no_grad():
            obj.weight.copy_(torch.randn_like(obj.weight) * 0.1 + (0 if zero else 1))
        return obj

    with torch.no_grad():
        x = torch.randn(37, width, device="cuda") * magnitude
        a = torch.randn(37, width, device="cuda", dtype=torch.bfloat16) * magnitude
        ins, post, pre = norm(keep), norm(keep), norm(False)
        last = norm(False)
        for dtype in [torch.bfloat16, torch.float32]:
            normalized, attention = norm_attention_inputs(x, ins, dtype)
            expected = ins(x)
            _bits_equal(normalized, expected.float())
            _bits_equal(attention, expected.to(dtype))
        for scale in [0.137, math.sqrt(1 / (2 * 88)), -0.731]:
            expected = x + post(a) * scale
            value, mlp_input = post_attention_and_mlp_input(a, x, post, pre, scale)
            _bits_equal(value, expected)
            _bits_equal(mlp_input, pre(expected))
            for final_norm in [None, last]:
                y = final_norm(a) if final_norm is not None else a
                _bits_equal(scaled_residual(a, x, scale, final_norm), x + y * scale)
