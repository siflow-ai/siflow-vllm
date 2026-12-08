# SPDX-License-Identifier: Apache-2.0
"""Paged reference backend for CUDA bring-up, with scheduler-owned KV state.

Prefill uses the checkpoint's ISA oracle. Uniform decode/verification batches
use capture-safe kernels with the same precision contract.
"""

import torch

from vllm.forward_context import get_forward_context
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.registry import register_backend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)

from .ops import attention_reference


class M2MetadataBuilder(TritonAttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH


def gather_cache(layer, cache, meta, request, length):
    """Read logical positions through this cache group's own block table."""
    block_size = cache.shape[2]
    positions = torch.arange(length, device=cache.device)
    pages = meta.block_table[request, positions // block_size].long()
    values = cache.transpose(1, 2)[pages, positions % block_size]
    keys, values = values.split(layer.head_size, -1)
    if cache.dtype == torch.uint8:
        keys, values = keys.view(torch.float8_e4m3fn), values.view(torch.float8_e4m3fn)
    return keys.to(torch.bfloat16) * layer._k_scale, values.to(
        torch.bfloat16
    ) * layer._v_scale


class M2AttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The reference computes with BF16 Q; FP8 cache storage is independent.
        self.supports_quant_query_input = False

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "M2 reference attention does not quantize its output"
            )
        output.zero_()
        if attn_metadata is None:
            return output
        owner = layer.m2_owner
        if owner.raw_cache_only:
            return output
        meta = attn_metadata
        if (
            meta.max_query_len <= owner.max_decode_query_len
            and kv_cache.dtype == torch.bfloat16
        ):
            from .decode import attend, index_scores

            if owner.use_isa and owner.targets:
                raw_meta = get_forward_context().attn_metadata[
                    owner.index_cache.layer_name
                ]
                idx_q, idx_w = owner.projected
                width = len(owner.targets)
                for slot, target in enumerate(owner.targets):
                    branch_q = idx_q.chunk(width, dim=-2)[slot]
                    branch_w = idx_w.chunk(width, dim=-1)[slot]
                    if owner.indexer.head_aggregation == "weighted_sum":
                        branch_w = branch_w * width**0.5
                    scores = index_scores(
                        branch_q,
                        branch_w,
                        owner.index_cache,
                        raw_meta,
                        owner.positions,
                        owner.indexer,
                        owner.max_model_len,
                        owner.config.rms_norm_eps,
                    )
                    selected, valid = owner.isa.select_block_scores(
                        scores,
                        owner.positions,
                        topk=owner.config.isa_indexer_topk,
                        token_length=owner.max_model_len,
                        block_size=owner.config.isa_indexer_block_size,
                        fixed_prefix_blocks=owner.config.isa_indexer_fixed_prefix_blocks,
                        fixed_suffix_blocks=owner.config.isa_indexer_fixed_suffix_blocks,
                    )
                    owner.selections[target] = selected.contiguous()
            return attend(
                query,
                kv_cache,
                meta,
                owner.positions,
                output,
                sink=owner.sink_token,
                window=owner.window,
                selected=owner.selections[owner.index] if owner.use_isa else None,
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("M2 prefill reference must run outside CUDA Graph")
        starts, lengths = meta.query_start_loc.tolist(), meta.seq_lens.tolist()
        for request, length in enumerate(lengths):
            begin, end = starts[request : request + 2]
            if begin == end:
                continue
            k, v = gather_cache(layer, kv_cache, meta, request, length)
            positions = torch.arange(
                length - (end - begin), length, device=query.device
            )
            if owner.use_isa and owner.targets:
                context = get_forward_context()
                raw_meta = context.attn_metadata[owner.index_cache.layer_name]
                raw, _ = gather_cache(
                    owner.index_cache,
                    owner.index_cache.kv_cache,
                    raw_meta,
                    request,
                    length,
                )
                raw = raw[:, 0]
                idx_q, idx_w = owner.projected
                for slot, target in enumerate(owner.targets):
                    branch_q = idx_q[begin:end].chunk(len(owner.targets), dim=-2)[slot]
                    branch_w = idx_w[begin:end].chunk(len(owner.targets), dim=-1)[slot]
                    if owner.indexer.head_aggregation == "weighted_sum":
                        branch_w = branch_w * len(owner.targets) ** 0.5
                    chunks = []
                    for offset in range(0, end - begin, 16):
                        pos = positions[offset : offset + 16]
                        scores = owner.isa.mean_block_scores(
                            branch_q[offset : offset + 16],
                            raw,
                            branch_w[offset : offset + 16],
                            pos,
                            block_size=owner.config.isa_indexer_block_size,
                            scale=owner.config.isa_indexer_head_dim**-0.5,
                            k_norm_weight=owner.indexer.k_norm.weight,
                            k_norm_eps=owner.config.rms_norm_eps,
                            inv_freq=owner.indexer.rotary_emb.inv_freq,
                            rope_dim=owner.indexer.rope_dim,
                        )
                        chunks.append(
                            owner.isa.select_block_scores(
                                scores,
                                pos,
                                topk=owner.config.isa_indexer_topk,
                                token_length=length,
                                block_size=owner.config.isa_indexer_block_size,
                                fixed_prefix_blocks=owner.config.isa_indexer_fixed_prefix_blocks,
                                fixed_suffix_blocks=owner.config.isa_indexer_fixed_suffix_blocks,
                            )
                        )
                    owner.selections[target, request] = tuple(
                        torch.cat([chunk[i] for chunk in chunks]) for i in range(2)
                    )
            for offset in range(0, end - begin, 16):
                q = query[begin + offset : min(begin + offset + 16, end)]
                if owner.use_isa:
                    selected, valid = owner.selections[owner.index, request]
                    result = owner.isa.sparse_attention_reference(
                        q,
                        k,
                        v,
                        selected[offset : offset + 16],
                        valid[offset : offset + 16],
                        scale=self.scale,
                        sink_key=owner.sink_token,
                    )
                else:
                    result = attention_reference(
                        q,
                        k,
                        v,
                        positions=positions[offset : offset + 16],
                        scale=self.scale,
                        sink=owner.sink_token,
                        window=owner.window,
                    )
                output[begin + offset : begin + offset + q.shape[0]].copy_(result)
        return output


@register_backend("M2_REFERENCE")
class M2AttentionBackend(TritonAttentionBackend):
    supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8", "fp8_e4m3"]

    @staticmethod
    def get_name():
        return "M2_REFERENCE"

    @staticmethod
    def get_impl_cls():
        return M2AttentionImpl

    @staticmethod
    def get_builder_cls():
        return M2MetadataBuilder
