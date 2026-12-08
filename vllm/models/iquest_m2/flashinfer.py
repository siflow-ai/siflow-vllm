# SPDX-License-Identifier: Apache-2.0
"""FlashInfer GQA prefill with M2's learned sink keys and inclusive window."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["length", "request"])
def _gather(
    CACHE,
    SINK,
    TABLE,
    KS,
    VS,
    K,
    V,
    length,
    request,
    CB: tl.constexpr,
    CH: tl.constexpr,
    CT: tl.constexpr,
    TB: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    PAGE: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    NSINK: tl.constexpr,
    BYTE: tl.constexpr,
    B: tl.constexpr,
):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    head = tl.program_id(1)
    dims = tl.arange(0, D)
    token = rows - NSINK
    valid = (token >= 0) & (token < length)
    page = tl.load(TABLE + request * TB + token // PAGE, valid, 0).to(tl.int64)
    address = page[:, None] * CB + head * CH + (token % PAGE)[:, None] * CT
    key = tl.load(CACHE + address + dims[None, :], valid[:, None])
    value = tl.load(CACHE + address + D + dims[None, :], valid[:, None])
    if BYTE:
        key = key.to(tl.float8e4nv, bitcast=True)
        value = value.to(tl.float8e4nv, bitcast=True)
    key = (key.to(tl.float32) * tl.load(KS)).to(tl.bfloat16)
    value = (value.to(tl.float32) * tl.load(VS)).to(tl.bfloat16)
    if NSINK > 0:
        sink = tl.load(
            SINK + rows[:, None] * S0 + head * S1 + dims[None, :],
            (rows < NSINK)[:, None],
            0,
        )
        key = tl.where((rows < NSINK)[:, None], sink, key)
        value = tl.where((rows < NSINK)[:, None], 0.0, value)
    output = (rows[:, None].to(tl.int64) * H + head) * D + dims[None, :]
    tl.store(K + output, key, (rows < length + NSINK)[:, None])
    tl.store(V + output, value, (rows < length + NSINK)[:, None])


@triton.jit(do_not_specialize=["rows", "columns", "begin"])
def _mask(POS, MASK, rows, columns, begin, NSINK: tl.constexpr, WINDOW: tl.constexpr):
    byte = tl.program_id(0) * 128 + tl.arange(0, 128)
    lane = tl.arange(0, 8)
    bit = byte[:, None].to(tl.int64) * 8 + lane[None, :]
    row, column = bit // columns, bit % columns
    position = tl.load(POS + begin + row, row < rows, 0)
    token = column - NSINK
    visible = (column < NSINK) | (
        (token <= position) & ((position - token <= WINDOW) | (WINDOW < 0))
    )
    value = tl.sum(tl.where((row < rows) & visible, 1 << lane[None, :], 0), 1)
    total = rows.to(tl.int64) * columns
    tl.store(MASK + byte, value.to(tl.uint8), byte < tl.cdiv(total, 8))


@triton.jit(do_not_specialize=["size", "begin"])
def _copy(VALUES, OUT, size, begin, B: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(
        OUT + begin + offsets,
        tl.load(VALUES + offsets, offsets < size, 0),
        offsets < size,
    )


def prefill(query, cache, meta, positions, output, *, sink, window, k_scale, v_scale):
    from flashinfer import single_prefill_with_kv_cache

    if not hasattr(meta, "m2_prefill_rows"):
        starts = meta.query_start_loc.cpu().tolist()
        lengths = meta.seq_lens.cpu().tolist()
        meta.m2_prefill_rows = [
            (i, starts[i], starts[i + 1], length)
            for i, length in enumerate(lengths)
            if starts[i] < starts[i + 1]
        ]
    heads, dim = cache.shape[1], query.shape[2]
    sinks = sink.shape[0] if sink is not None else 0
    for request, begin, end, length in meta.m2_prefill_rows:
        columns = length + sinks
        k = torch.empty((columns, heads, dim), dtype=query.dtype, device=query.device)
        v = torch.empty_like(k)
        _gather[(triton.cdiv(columns, 32), heads)](
            cache,
            sink if sink is not None else query,
            meta.block_table,
            k_scale,
            v_scale,
            k,
            v,
            length,
            request,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            meta.block_table.stride(0),
            sink.stride(0) if sinks else 0,
            sink.stride(1) if sinks else 0,
            cache.shape[2],
            heads,
            dim,
            sinks,
            cache.dtype == torch.uint8,
            32,
        )
        native_causal = window is None and dim >= 64
        packed = None
        if not native_causal:
            masks = getattr(meta, "m2_flashinfer_masks", None)
            if masks is None:
                masks = meta.m2_flashinfer_masks = {}
            mask_key = (request, sinks, window)
            packed = masks.get(mask_key)
            if packed is None:
                size = triton.cdiv((end - begin) * columns, 8)
                packed = torch.empty(size, device=query.device, dtype=torch.uint8)
                _mask[(triton.cdiv(size, 128),)](
                    positions,
                    packed,
                    end - begin,
                    columns,
                    begin,
                    sinks,
                    window if window is not None else -1,
                )
                masks[mask_key] = packed
        # Bottom-right causal alignment includes the prepended sink keys for
        # every query, without a quadratic custom mask. FA3 does not support
        # our SWA custom mask. Small test heads use paged Triton in the caller.
        result = single_prefill_with_kv_cache(
            query[begin:end],
            k,
            v,
            packed_custom_mask=packed,
            causal=native_causal,
            sm_scale=dim**-0.5,
            use_fp16_qk_reduction=False,
            backend="fa3" if native_causal else "fa2",
        )
        size = result.numel()
        _copy[(triton.cdiv(size, 512),)](
            result,
            output,
            size,
            begin * query.shape[1] * dim,
            512,
        )
    return output
