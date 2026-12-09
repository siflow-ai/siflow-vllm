# SPDX-License-Identifier: Apache-2.0
"""Paged M2 CUDA attention for prefill, decode and mixed scheduler steps."""

import torch

from vllm.forward_context import get_forward_context
from vllm.triton_utils import triton
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.registry import register_backend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)

from .decode import attend, prepare_index_pool, swa_prefill
from .flashinfer import prefill
from .flashinfer_sparse import sparse_prefill, supports_fp32_decode
from .kv_cache import CACHE_DTYPES
from .selection import select_index_blocks


class M2MetadataBuilder(TritonAttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH


class M2AttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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
            raise NotImplementedError("M2 attention does not quantize its output")
        output.zero_()
        if attn_metadata is None:
            return output
        owner = layer.m2_owner
        if owner.raw_cache_only:
            return output
        meta = attn_metadata
        graph_decode = meta.max_query_len <= owner.max_decode_query_len
        # Mixed steps advance decode lengths one token at a time. Bucket the
        # eager score width instead of compiling a new kernel for every length.
        max_len = (
            owner.max_model_len
            if graph_decode
            else min(owner.max_model_len, triton.next_power_of_2(meta.max_seq_len))
        )
        if owner.use_isa and owner.targets:
            raw_meta = get_forward_context().attn_metadata[owner.index_cache.layer_name]
            idx_q, idx_w = owner.projected
            width = len(owner.targets)
            pooled = prepare_index_pool(
                owner.index_cache,
                raw_meta,
                owner.indexer,
                max_len,
                owner.config.rms_norm_eps,
                positions=owner.positions,
            )
            for slot, target in enumerate(owner.targets):
                branch_q = idx_q.chunk(width, dim=-2)[slot]
                branch_w = idx_w.chunk(width, dim=-1)[slot]
                selected = select_index_blocks(
                    branch_q,
                    branch_w,
                    owner.index_cache,
                    raw_meta,
                    meta,
                    owner.positions,
                    owner.indexer,
                    max_len,
                    owner.config.rms_norm_eps,
                    pooled,
                    topk=owner.config.isa_indexer_topk,
                    prefix=owner.config.isa_indexer_fixed_prefix_blocks,
                    suffix=owner.config.isa_indexer_fixed_suffix_blocks,
                    weight_scale=width**0.5
                    if owner.indexer.head_aggregation == "weighted_sum"
                    else 1.0,
                    group=owner.index_row_group if not graph_decode else None,
                )
                owner.selections[target] = selected
        # Each target consumes its selection once. Release it after launch
        # instead of retaining every layer's expanded IDs until forward ends.
        selected = owner.selections.pop(owner.index) if owner.use_isa else None
        if (
            not owner.use_isa
            and not graph_decode
            and owner.window is None
            and query.shape[-1] >= 64
        ):
            return prefill(
                query,
                kv_cache,
                meta,
                owner.positions,
                output,
                sink=owner.sink_token,
                window=owner.window,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
            )
        if (
            not graph_decode
            and owner.use_isa
            and kv_cache.dtype in CACHE_DTYPES
            and kv_cache.shape[1] == 1
            and kv_cache.is_contiguous()
            and owner.config.isa_indexer_fixed_suffix_blocks > 0
            and owner.config.isa_indexer_topk % 4 == 0
            and query.shape[-1] >= 64
            and supports_fp32_decode()
        ):
            from .sparse_prefill import (
                supports_tensor_core_prefill,
                tensor_core_prefill,
            )

            if supports_tensor_core_prefill(query, kv_cache):
                return tensor_core_prefill(
                    query,
                    kv_cache,
                    meta,
                    owner.positions,
                    output,
                    sink=owner.sink_token,
                    selected=selected,
                    k_scale=layer._k_scale,
                    v_scale=layer._v_scale,
                )
            if kv_cache.dtype != torch.bfloat16:
                from .sparse_decode import sparse_decode

                return sparse_decode(
                    query,
                    kv_cache,
                    meta,
                    owner.positions,
                    output,
                    sink=owner.sink_token,
                    selected=selected,
                    k_scale=layer._k_scale,
                    v_scale=layer._v_scale,
                )
            return sparse_prefill(
                query,
                kv_cache,
                meta,
                owner.positions,
                output,
                sink=owner.sink_token,
                selected=selected,
            )
        if (
            not graph_decode
            and owner.window is not None
            and kv_cache.dtype in CACHE_DTYPES
            and query.dtype == torch.bfloat16
        ):
            return swa_prefill(
                query,
                kv_cache,
                meta,
                owner.positions,
                output,
                sink=owner.sink_token,
                window=owner.window,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
            )
        if (
            graph_decode
            and not owner.use_isa
            and kv_cache.dtype in CACHE_DTYPES
            and query.dtype == torch.bfloat16
        ):
            # Reuse the two-pass tiled kernel: globally normalized BF16 P,
            # FP32 scores/LSE/PV, including learned zero-valued sink tokens.
            return swa_prefill(
                query,
                kv_cache,
                meta,
                owner.positions,
                output,
                sink=owner.sink_token,
                window=owner.window
                if owner.window is not None
                else owner.max_model_len,
                block_query=16,
                block_key=128,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
            )
        if graph_decode and owner.use_isa and kv_cache.dtype in CACHE_DTYPES:
            from .sparse_decode import sparse_decode

            return sparse_decode(
                query,
                kv_cache,
                meta,
                owner.positions,
                output,
                sink=owner.sink_token,
                selected=selected,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
            )
        return attend(
            query,
            kv_cache,
            meta,
            owner.positions,
            output,
            sink=owner.sink_token,
            window=owner.window,
            selected=selected,
            k_scale=layer._k_scale,
            v_scale=layer._v_scale,
            block_tokens=128,
        )


@register_backend("M2_CUDA")
class M2AttentionBackend(TritonAttentionBackend):
    supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8", "fp8_e4m3"]

    @staticmethod
    def get_name():
        return "M2_CUDA"

    @staticmethod
    def get_impl_cls():
        return M2AttentionImpl

    @staticmethod
    def get_builder_cls():
        return M2MetadataBuilder
