# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm.models.iquest_m2.ops import M2RMSNorm, apply_rope, attention_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("value", [float("nan"), -float("inf"), 0.0])
def test_cuda_router_warmup_indices_remain_valid(value):
    from vllm.models.iquest_m2.elementwise import router

    logits = torch.full((4, 9), value, device="cuda")
    _, ids = router(logits, 6)
    assert bool(((ids >= 0) & (ids < 8)).all())
    assert bool((ids.sort(-1).values[:, 1:] != ids.sort(-1).values[:, :-1]).all())


def test_cuda_selection_fixed_blocks_and_ties():
    from vllm.models.iquest_m2.selection import select_blocks

    scores = torch.zeros(2, 600, device="cuda")
    positions = torch.tensor([2399, 2395], device="cuda")
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([2400], device="cuda", dtype=torch.int32),
    )
    ids, valid = select_blocks(
        scores.clone(),
        positions,
        meta,
        topk=2176,
        max_len=2400,
        prefix=1,
        suffix=2,
    )
    for row, last in enumerate([599, 598]):
        expected_scores = scores[row].clone()
        expected_scores[last + 1 :] = -torch.inf
        expected_scores[0] = torch.finfo(torch.float32).max
        expected_scores[last - 1 : last + 1] = torch.finfo(torch.float32).max
        blocks = expected_scores.argsort(descending=True, stable=True)[:544]
        expected_ids = (blocks[:, None] * 4 + torch.arange(4, device="cuda")).flatten()
        assert torch.equal(ids[row], expected_ids.int())
        assert bool(valid[row].all())


@pytest.mark.parametrize("keep_fp32", [False, True])
def test_cuda_norm_packed_qkv_view(keep_fp32):
    torch.manual_seed(7)
    norm = M2RMSNorm(128, 1e-6, keep_fp32=keep_fp32).cuda().bfloat16()
    packed = torch.randn(33, 8 * 128, device="cuda", dtype=torch.bfloat16)
    query = packed[:, 128 : 7 * 128].view(33, 6, 128)
    expected = query.float() * torch.rsqrt(
        query.float().square().mean(-1, keepdim=True) + 1e-6
    )
    expected *= norm.weight.float()
    if not keep_fp32:
        expected = expected.bfloat16()
    torch.testing.assert_close(norm(query), expected, rtol=0.008, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_rope_long_positions(dtype):
    torch.manual_seed(8)
    query = torch.randn(33, 6, 128, device="cuda", dtype=dtype)
    positions = torch.arange(512000, 512033, device="cuda")
    frequency = 10000000.0 ** (
        -torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64
    )
    angle = positions.float()[:, None] * frequency[None]
    angle = torch.cat((angle, angle), -1)[:, None]
    x = query[..., :64]
    rotated = torch.cat((-x[..., 32:], x[..., :32]), -1)
    expected = torch.cat(
        (
            x * angle.cos().to(dtype) + rotated * angle.sin().to(dtype),
            query[..., 64:],
        ),
        -1,
    )
    actual = apply_rope(query, positions, dim=64, theta=10000000.0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("byte_cache", [False, True])
def test_cuda_fp8_cache_mixed_requests(byte_cache):
    from vllm.models.iquest_m2.decode import attend

    torch.manual_seed(9)
    length, page, dim = 48, 16, 128
    keys = torch.randn(length, 1, dim, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    ks = torch.tensor(0.07, device="cuda")
    vs = torch.tensor(0.11, device="cuda")
    cache = torch.cat((keys / ks, values / vs), -1).to(torch.float8_e4m3fn)
    cache = cache.view(3, page, 1, 2 * dim).transpose(1, 2).contiguous()
    # One decode row plus a three-row prefill chunk in a separate request.
    positions = torch.tensor([16, 30, 31, 32], device="cuda")
    query = torch.randn(4, 6, dim, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[0, 1, 2], [2, 0, 1]], device="cuda", dtype=torch.int32)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 4], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([17, 33], device="cuda", dtype=torch.int32),
        block_table=table,
    )
    sink = torch.randn(8, 1, dim, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(query)
    attend(
        query,
        cache.view(torch.uint8) if byte_cache else cache,
        meta,
        positions,
        output,
        sink=sink,
        window=8,
        k_scale=ks,
        v_scale=vs,
        block_tokens=128,
    )
    decoded = cache.float().bfloat16()
    for request, begin, end, total in [(0, 0, 1, 17), (1, 1, 4, 33)]:
        kv = decoded[table[request].long()].transpose(1, 2).reshape(-1, 1, 2 * dim)
        k = (kv[:total, :, :dim].float() * ks).bfloat16()
        v = (kv[:total, :, dim:].float() * vs).bfloat16()
        expected = attention_reference(
            query[begin:end],
            k,
            v,
            positions=positions[begin:end],
            scale=dim**-0.5,
            sink=sink,
            window=8,
        )
        torch.testing.assert_close(output[begin:end], expected, atol=0.002, rtol=0.02)
