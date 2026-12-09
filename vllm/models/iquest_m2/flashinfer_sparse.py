# SPDX-License-Identifier: Apache-2.0
"""Sparse paged SIMT attention, preserving FP32 probabilities and sink correction."""

import torch

from vllm.models.iquest_m2.decode import _request_row
from vllm.triton_utils import tl, triton


def supports_fp32_decode():
    from flashinfer.jit.utils import filename_safe_dtype_map

    return torch.float32 in filename_safe_dtype_map


@triton.jit(do_not_specialize=["NREQ"], do_not_specialize_on_alignment=["POS"])
def _compact(
    SELECTED,
    POS,
    QSTART,
    TABLE,
    INDPTR,
    IDS,
    TABLE_S: tl.constexpr,
    NREQ,
    NR: tl.constexpr,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, B)
    token = tl.load(SELECTED + row * TOPK + slot, slot < TOPK, 2147483647)
    pos = tl.load(POS + row)
    valid = (slot < TOPK) & (token >= 0) & (token <= pos)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    req, active = _request_row(QSTART, row, NREQ, NR)
    physical = tl.load(TABLE + req * TABLE_S + token // PAGE, valid & active, 0)
    offset = tl.load(INDPTR + row)
    tl.store(IDS + offset + rank, physical * PAGE + token % PAGE, valid & active)


@triton.jit
def _correct(
    Q,
    SINK,
    VALUE,
    LSE,
    OUT,
    HQ: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    NS: tl.constexpr,
    SS: tl.constexpr,
    SH: tl.constexpr,
    BS: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    q = tl.load(Q + row * QS + head * QH + d).to(tl.float32)
    lse = tl.load(LSE + row * HQ + head) * 0.6931471805599453
    factor = 1.0
    if NS > 0:
        s = tl.arange(0, BS)
        sink = tl.load(SINK + s[:, None] * SS + d[None, :], (s < NS)[:, None], 0).to(
            tl.float32
        )
        score = tl.sum(sink * q[None, :], 1) * (D**-0.5)
        score = tl.where(s < NS, score, -float("inf"))
        maximum = tl.max(score, 0)
        slse = maximum + tl.log(tl.sum(tl.exp(score - maximum), 0))
        factor = 1 / (1 + tl.exp(slse - lse))
    value = tl.load(VALUE + (row * HQ + head) * D + d)
    tl.store(OUT + (row * HQ + head) * D + d, value * factor)


def sparse_prefill(query, cache, meta, positions, output, *, sink, selected):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    assert cache.dtype == torch.bfloat16 and cache.shape[1] == 1
    topk = selected.shape[1]
    state = getattr(meta, "m2_simt_state", None)
    if state is None:
        starts = meta.query_start_loc.cpu().tolist()
        # Dummy warmup can deliberately use all-zero positions even when its
        # synthetic sequence lengths describe a full prefill. Plan from the
        # same positions that selection and compaction actually consume.
        cpu_positions = positions[: starts[-1]].cpu().to(torch.int32)
        counts = ((cpu_positions + 4) // 4).clamp(max=topk // 4) * 4 - (
            3 - cpu_positions % 4
        )
        indptr = torch.cat(
            (torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32))
        )
        n = len(counts)
        indices = torch.empty(n * topk, device=query.device, dtype=torch.int32)
        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            torch.empty(64 * 1024 * 1024, device=query.device, dtype=torch.uint8),
            kv_layout="HND",
            use_tensor_cores=False,
        )
        wrapper.plan(
            indptr,
            indices,
            torch.ones(n, dtype=torch.int32),
            query.shape[1],
            1,
            query.shape[2],
            1,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.float32,
        )
        state = meta.m2_simt_state = (n, wrapper, indices, indptr.to(query.device))
    n, wrapper, indices, indptr_gpu = state
    # One warp covers ragged tails without compiling each request count.
    _compact[(n,)](
        selected,
        positions,
        meta.query_start_loc,
        meta.block_table,
        indptr_gpu,
        indices,
        meta.block_table.stride(0),
        meta.query_start_loc.shape[0] - 1,
        triton.next_power_of_2(max(32, meta.query_start_loc.shape[0] - 1)),
        topk,
        cache.shape[2],
        triton.next_power_of_2(topk),
        num_warps=8,
    )
    flat = cache.view(-1, 1, 1, 2 * query.shape[2])
    values, lse = wrapper.run(
        query[:n],
        (flat[..., : query.shape[2]], flat[..., query.shape[2] :]),
        return_lse=True,
    )
    _correct[(n, query.shape[1])](
        query,
        sink if sink is not None else query,
        values,
        lse,
        output,
        query.shape[1],
        query.shape[2],
        query.stride(0),
        query.stride(1),
        sink.shape[0] if sink is not None else 0,
        sink.stride(0) if sink is not None else 0,
        sink.stride(1) if sink is not None else 0,
        triton.next_power_of_2(sink.shape[0]) if sink is not None else 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
