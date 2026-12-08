# SPDX-License-Identifier: Apache-2.0
"""Keep completed BF16 Indexer groups in the raw cache's otherwise unused V.

Raw K remains unchanged for causal partial groups. A completed four-token
mean/norm/RoPE is stored at its first token's V slot, so native page reuse,
copying and prefix caching carry the pooled key with the raw keys. Rewriting
speculative tokens refreshes the group when its final token is written again.
"""

import torch

from vllm.models.iquest_m2.decode import _pool_keys, query_tiles
from vllm.triton_utils import tl, triton


@triton.jit
def _update(
    RAW,
    TABLE,
    SEQ,
    QSTART,
    POS,
    GAMMA,
    FREQ,
    POOL,
    REQ,
    ROWS,
    RS: tl.constexpr,
    RN: tl.constexpr,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    ROPE: tl.constexpr,
    EPS: tl.constexpr,
    BQ: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    req = tl.load(REQ + tile)
    row = tl.load(ROWS + tile)
    if req >= 0:
        end = tl.minimum(row + BQ, tl.load(QSTART + req + 1))
        first = tl.load(POS + row)
        last = tl.load(POS + end - 1)
        length = tl.load(SEQ + req)
        group = first // 4 + tl.arange(0, B)
        start = group * 4
        valid = (start + 3 >= first) & (start + 3 <= last) & (start + 3 < length)
        value = _pool_keys(
            RAW,
            TABLE,
            GAMMA,
            FREQ,
            req,
            start,
            tl.full((B,), 4, tl.int32),
            valid,
            length,
            length - 1,
            RS,
            RN,
            TS,
            PAGE,
            D,
            B,
            ROPE,
            EPS,
        )
        page = tl.load(TABLE + req * TS + start // PAGE, valid, 0)
        dims = tl.arange(0, D)
        tl.store(
            POOL
            + page[:, None].to(tl.int64) * RS
            + (start % PAGE)[:, None] * RN
            + D
            + dims[None, :],
            value,
            valid[:, None],
        )


@triton.jit
def _gather(
    POOL,
    TABLE,
    SEQ,
    OUT,
    TS: tl.constexpr,
    RS: tl.constexpr,
    RN: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
):
    req, tile = tl.program_id(0), tl.program_id(1)
    groups = tile * B + tl.arange(0, B)
    dims = tl.arange(0, D)
    length = tl.load(SEQ + req)
    valid = (groups < NB) & (groups * 4 + 4 <= length)
    page = tl.load(TABLE + req * TS + groups * 4 // PAGE, valid, 0)
    value = tl.load(
        POOL
        + page[:, None].to(tl.int64) * RS
        + (groups * 4 % PAGE)[:, None] * RN
        + D
        + dims[None, :],
        valid[:, None],
        0,
    )
    tl.store(
        OUT + (req * NB + groups[:, None]) * D + dims[None, :],
        value,
        (groups < NB)[:, None],
    )


def cached_index_pool(raw_layer, meta, indexer, max_len, eps, positions):
    raw = raw_layer.kv_cache
    page = raw.shape[2]
    d = indexer.head_dim
    assert raw.dtype == torch.bfloat16 and page % 4 == 0
    pool = raw
    n = positions.numel()
    nr = meta.seq_lens.shape[0]
    req, rows = query_tiles(meta, n, 64)
    _update[(req.shape[0],)](
        raw,
        meta.block_table,
        meta.seq_lens,
        meta.query_start_loc,
        positions,
        indexer.k_norm.weight,
        indexer.rotary_emb.inv_freq,
        pool,
        req,
        rows,
        raw.stride(0),
        raw.stride(2),
        meta.block_table.stride(0),
        page,
        d,
        indexer.rope_dim,
        eps,
        64,
        32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    nb = triton.cdiv(max_len, 4)
    out = torch.empty(nr, nb, d, device=raw.device, dtype=raw.dtype)
    _gather[(nr, triton.cdiv(nb, 32))](
        pool,
        meta.block_table,
        meta.seq_lens,
        out,
        meta.block_table.stride(0),
        raw.stride(0),
        raw.stride(2),
        page,
        d,
        nb,
        32,
        num_warps=4,
    )
    return out
