# SPDX-License-Identifier: Apache-2.0
"""CUDA E4M3 KV decode shared by paged attention kernels."""

import torch

from vllm.triton_utils import tl, triton

CACHE_DTYPES = (torch.bfloat16, torch.uint8, torch.float8_e4m3fn)


@triton.jit
def decode_kv(value, scale, FP8: tl.constexpr):
    if FP8:
        if value.dtype == tl.uint8:
            value = value.to(tl.float8e4nv, bitcast=True)
        value = (value.to(tl.float32) * tl.load(scale)).to(tl.bfloat16)
    return value


def validate_cache(cache, k_scale, v_scale):
    if cache.dtype not in CACHE_DTYPES:
        raise ValueError("M2 KV requires BF16 or E4M3 storage")
    if cache.dtype != torch.bfloat16 and (k_scale is None or v_scale is None):
        raise ValueError("FP8 KV requires explicit K and V scales")

    if cache.dtype != torch.bfloat16:
        for scale in (k_scale, v_scale):
            if (
                scale.numel() != 1
                or scale.dtype != torch.float32
                or scale.device != cache.device
            ):
                raise ValueError("M2 FP8 KV requires per-tensor FP32 device scales")
    # Read byte payloads uniformly: Triton cannot mask-load E4M3 with an int zero.
    return cache.view(torch.uint8) if cache.dtype == torch.float8_e4m3fn else cache
