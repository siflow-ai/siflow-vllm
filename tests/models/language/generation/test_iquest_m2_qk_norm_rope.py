# SPDX-License-Identifier: Apache-2.0
"""Keep the unfused normalization/RoPE rounding contract, including graph replay."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "shape", [(1, 3, 1, 32), (37, 6, 1, 128), (1, 12, 2, 128), (37, 48, 8, 128)]
)
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("fraction", [0, 1, 2])
def test_fused_qk_preserves_bf16_bits(shape, keep, zero, fraction):
    from vllm.models.iquest_m2.ops import M2RMSNorm, apply_rope
    from vllm.models.iquest_m2.qk_norm_rope import norm_rope

    torch.manual_seed(430)
    n, heads, kvheads, dim = shape
    rope = dim * fraction // 2
    qn = M2RMSNorm(dim, 1e-6, keep_fp32=keep, zero_centered=zero).cuda().bfloat16()
    kn = M2RMSNorm(dim, 1e-6, keep_fp32=keep, zero_centered=zero).cuda().bfloat16()
    with torch.no_grad():
        for norm in (qn, kn):
            norm.weight.copy_(torch.randn_like(norm.weight) * 0.1 + (0 if zero else 1))
        packed = torch.randn(
            n, (heads + 2 * kvheads) * dim, device="cuda", dtype=torch.bfloat16
        )
        pos = torch.randint(-1, 1048580, (n,), device="cuda")

        def reference():
            q, k, _ = packed.split((heads * dim, kvheads * dim, kvheads * dim), -1)
            q = apply_rope(
                qn(q.reshape(n, heads, dim)), pos, dim=rope, theta=1e7
            ).bfloat16()
            k = apply_rope(
                kn(k.reshape(n, kvheads, dim)), pos, dim=rope, theta=1e7
            ).bfloat16()
            return q, k

        args = (packed, pos, qn, kn, heads, kvheads, rope, 1e7, 128)
        norm_rope(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = norm_rope(*args)
        for positions in (pos, torch.arange(n, device="cuda")):
            pos.copy_(positions)
            graph.replay()
            for a, b in zip(reference(), actual):
                assert torch.equal(a.view(torch.int16), b.view(torch.int16))
