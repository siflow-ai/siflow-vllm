# SPDX-License-Identifier: Apache-2.0
"""M2 CUDA adapter, ported from the Ascend M2 tensor-parallel model.

The HF checkpoint defines configuration and CPU OE semantics. Attention and
Indexer execution use CUDA kernels, including prefill and mixed steps.
"""

import math
import sys
from copy import copy
from types import SimpleNamespace

import torch
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import get_node_count
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix, sequence_parallel_chunk
from vllm.model_executor.utils import set_weight_attrs
from vllm.v1.attention.backend import max_decode_query_len

from .attention import M2AttentionBackend
from .indexer import M2Indexer
from .ops import M2RMSNorm, apply_rope, m2_router


def _single_node_tp_group():
    group = get_tp_group()
    return group if group.world_size > 1 and get_node_count() == 1 else None


def m2_replicated_projection(in_features, out_features, prefix, quant_config):
    # These projections were nn.Linear in the BF16/MXFP8 adapter. Opt in only
    # for explicitly listed weight-only exports, leaving existing formats alone.
    if quant_config is not None and quant_config.get_name() == "quant_tool":
        return ReplicatedLinear(
            in_features,
            out_features,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )
    return nn.Linear(in_features, out_features, bias=False)


class M2OEEmbedding(nn.Module):
    """Shard entire hash heads on CPU, as in the Ascend implementation."""

    def __init__(self, offsets, width):
        super().__init__()
        self.group = get_tp_group()
        heads = len(offsets) - 1
        if heads % self.group.world_size:
            raise ValueError("OE hash heads must be divisible by TP")
        self.local_heads = heads // self.group.world_size
        self.first_head = self.group.rank_in_group * self.local_heads
        self.first_row = offsets[self.first_head]
        self.full_shape = (offsets[-1], width)
        rows = offsets[self.first_head + self.local_heads] - self.first_row
        self.weight = nn.Parameter(
            torch.empty(rows, width, device="cpu"), requires_grad=False
        )

    def _apply(self, fn, recurse=True):
        dtype = fn(self.weight.new_empty(0)).dtype
        self.weight = nn.Parameter(self.weight.to(dtype=dtype), requires_grad=False)
        return self

    def load_table(self, value):
        if tuple(value.shape) != self.full_shape:
            raise ValueError(f"OE expected {self.full_shape}, got {tuple(value.shape)}")
        shard = value.narrow(0, self.first_row, self.weight.shape[0])
        # Materialize our shard in CPU memory instead of retaining a lazy mmap.
        self.weight.data.copy_(shard)


class M2MLP(nn.Module):
    def __init__(self, config, intermediate, prefix, quant_config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = (
            SituAndMul(config.situglu_beta1, config.situglu_beta2)
            if config.hidden_act in ("situ", "situglu")
            else SiluAndMul()
        )

    def forward(self, x):
        y, _ = self.gate_up_proj(x)
        y, _ = self.down_proj(self.act_fn(y))
        return y


class M2MoE(nn.Module):
    parallel_min_tokens = 2048

    def __init__(self, config, prefix, quant_config):
        super().__init__()
        if config.moe_sink_expert_gate_value is None:
            raise ValueError("Initial CUDA adapter requires a fixed shared-expert gate")
        if quant_config is not None and quant_config.get_name() == "quant_tool":
            for name in (f"{prefix}.gate", f"{prefix}.shared_experts.sink_gate"):
                if quant_config.is_layer_quantized(name):
                    raise ValueError("M2 router and sink gates must remain FP32")
        self.gate = nn.Linear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            dtype=torch.float32,
        )
        self.sink_gate = nn.Parameter(
            torch.empty(1, config.hidden_size, dtype=torch.float32)
        )
        self.fc1_latent_proj = m2_replicated_projection(
            config.hidden_size,
            config.moe_latent_size,
            f"{prefix}.fc1_latent_proj",
            quant_config,
        )
        self.fc2_latent_proj = m2_replicated_projection(
            config.moe_latent_size,
            config.hidden_size,
            f"{prefix}.fc2_latent_proj",
            quant_config,
        )
        self.experts = FusedMoEFactory(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            activation="situ"
            if config.hidden_act in ("situ", "situglu")
            else config.hidden_act,
            activation_situ_beta=config.situglu_beta1,
            activation_situ_linear_beta=config.situglu_beta2,
            renormalize=False,
            custom_routing_function=m2_router,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )
        self.shared = M2MLP(
            config,
            config.moe_shared_expert_intermediate_size,
            f"{prefix}.shared_experts.shared_experts.0",
            quant_config,
        )
        self.shared_scale = config.moe_sink_expert_gate_value
        self.row_group = _single_node_tp_group()

    def forward_branches(self, x):
        rows = x.shape[0]
        parallel = self.row_group is not None and rows >= self.parallel_min_tokens
        local = sequence_parallel_chunk(x) if parallel else x
        router_input = local.float()
        logits = torch.cat(
            (
                self.gate(router_input),
                nn.functional.linear(router_input, self.sink_gate),
            ),
            -1,
        )
        latent = self.fc1_latent_proj(local)
        if parallel:
            logits = self.row_group.all_gather(logits, dim=0)[:rows]
            latent = self.row_group.all_gather(latent, dim=0)[:rows]
        routed = self.experts(hidden_states=latent, router_logits=logits)
        if parallel:
            routed = sequence_parallel_chunk(routed)
        projected = self.fc2_latent_proj(routed)
        if parallel:
            projected = self.row_group.all_gather(projected, dim=0)[:rows]
        return projected, self.shared(x)

    def forward(self, x):
        projected, shared = self.forward_branches(x)
        return projected + shared * self.shared_scale


class M2Attention(nn.Module):
    def __init__(self, config, hf, index, targets, cache_config, prefix, quant_config):
        super().__init__()
        self.config, self.index, self.targets = config, index, targets
        self.raw_cache_only = False
        self.use_isa = bool(config.isa and config.isa_layer_pattern[index])
        group = get_tp_group()
        self.index_row_group = _single_node_tp_group()
        tp, kv, dim = group.world_size, config.num_key_value_heads, config.head_dim
        if config.num_attention_heads % tp or max(tp, kv) % min(tp, kv):
            raise ValueError("Incompatible M2 attention head counts and TP size")
        self.heads, self.kv_heads = config.num_attention_heads // tp, max(1, kv // tp)
        self.dim = dim
        self.q_size, self.kv_size = self.heads * dim, self.kv_heads * dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            dim,
            config.num_attention_heads,
            kv,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        norm_args = dict(
            zero_centered=config.qk_layernorm_zero_centered_gamma,
            keep_fp32=config.rmsnorm_keep_fp32,
        )
        self.q_norm = M2RMSNorm(dim, config.rms_norm_eps, **norm_args)
        self.k_norm = M2RMSNorm(dim, config.rms_norm_eps, **norm_args)
        self.rope_dim = (
            0
            if config.no_rope_pattern[index]
            else int(dim * config.rotary_percent) // 2 * 2
        )
        self.window = (
            config.window_size[0]
            if config.window_size is not None
            and (
                config.window_attention_pattern is None
                or config.window_attention_pattern[index]
            )
            else None
        )
        self.sink_token = (
            nn.Parameter(torch.empty(config.num_sink_tokens, self.kv_heads, dim))
            if config.enable_sink_token
            else None
        )
        if self.sink_token is not None:
            first_kv = group.rank_in_group // max(1, tp // kv) * self.kv_heads

            def load_sink(param, value):
                default_weight_loader(param, value.narrow(1, first_kv, self.kv_heads))

            set_weight_attrs(self.sink_token, {"weight_loader": load_sink})
        self.attn = Attention(
            self.heads,
            dim,
            dim**-0.5,
            num_kv_heads=self.kv_heads,
            cache_config=cache_config,
            prefix=f"{prefix}.attn",
            quant_config=quant_config
            if cache_config.cache_dtype.startswith("fp8")
            else None,
            # HF's left-window bound is inclusive; vLLM's cache window counts
            # the current token too. Use native HMA for page lifetime/MTP tails.
            per_layer_sliding_window=self.window + 1
            if self.window is not None
            else None,
            attn_backend=M2AttentionBackend,
        )
        object.__setattr__(self.attn, "m2_owner", self)
        if self.use_isa and targets:
            self.indexer = M2Indexer(config, f"{prefix}.indexer", quant_config)
            raw_config = copy(cache_config)
            raw_config.cache_dtype = "auto"
            raw_config.calculate_kv_scales = False
            self.index_cache = Attention(
                1,
                config.isa_indexer_head_dim,
                1.0,
                num_kv_heads=1,
                cache_config=raw_config,
                prefix=f"{prefix}.index_cache",
                attn_backend=M2AttentionBackend,
            )
            object.__setattr__(
                self.index_cache, "m2_owner", SimpleNamespace(raw_cache_only=True)
            )

    def forward(self, x, positions, selections):
        self.selections = selections
        self.positions = positions
        dtype = self.q_norm.weight.dtype
        x = x.to(dtype)
        if self.use_isa and self.targets:
            idx_q, idx_w, raw = self.indexer(x, positions)
            self.projected = idx_q, idx_w
            raw = raw[:, None].contiguous()
            self.index_cache(raw, raw, raw)
        packed, _ = self.qkv_proj(x)
        q, k, v = packed.split((self.q_size, self.kv_size, self.kv_size), -1)
        if packed.is_cuda and dtype == torch.bfloat16:
            from .qk_norm_rope import norm_rope

            q, k = norm_rope(
                packed,
                positions,
                self.q_norm,
                self.k_norm,
                self.heads,
                self.kv_heads,
                self.rope_dim,
                self.config.rope_theta,
                self.max_model_len,
            )
        else:
            q = self.q_norm(q.reshape(-1, self.heads, self.dim))
            k = self.k_norm(k.reshape(-1, self.kv_heads, self.dim))
            q = apply_rope(
                q, positions, dim=self.rope_dim, theta=self.config.rope_theta
            )
            k = apply_rope(
                k, positions, dim=self.rope_dim, theta=self.config.rope_theta
            )
        y = self.attn(q.to(dtype).flatten(1), k.to(dtype).flatten(1), v)
        y, _ = self.o_proj(y)
        return y


class M2DecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        hf,
        index,
        targets,
        cache_config,
        prefix,
        quant_config,
        *,
        mtp=False,
    ):
        super().__init__()
        self.first = index == 0 and not mtp
        self.self_attn = M2Attention(
            config,
            hf,
            index,
            targets,
            cache_config,
            f"{prefix}.self_attn",
            quant_config,
        )
        self.input_layernorm = M2RMSNorm(
            config.hidden_size, config.rms_norm_eps, keep_fp32=config.rmsnorm_keep_fp32
        )
        self.post_self_attention_layernorm = M2RMSNorm(
            config.hidden_size, config.rms_norm_eps, keep_fp32=config.rmsnorm_keep_fp32
        )
        self.pre_mlp_layernorm = M2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_mlp_layernorm = (
            M2RMSNorm(config.hidden_size, config.rms_norm_eps)
            if self.first
            else nn.Identity()
        )
        self.mlp = (
            M2MoE(config, f"{prefix}.mlp", quant_config)
            if mtp or config.moe_layer_pattern[index]
            else M2MLP(config, config.intermediate_size, f"{prefix}.mlp", quant_config)
        )
        self.attn_scale = (
            config.first_layer_attn_out_scale if self.first else config.attn_out_scale
        )
        self.ffn_scale = (
            config.first_layer_ffn_out_scale if self.first else config.ffn_out_scale
        )

        if quant_config is not None:
            from .hybrid import install_hybrid_backends

            install_hybrid_backends(self)

    def forward(self, x, positions, selections):
        if x.is_cuda:
            from .fused_norms import (
                norm_attention_inputs,
                post_attention_and_mlp_input,
                scaled_residual,
            )

            normalized, attention_input = norm_attention_inputs(
                x, self.input_layernorm, self.self_attn.q_norm.weight.dtype
            )
            residual = x.float() if self.first else normalized
            attended = self.self_attn(attention_input, positions, selections)
            x, mlp_input = post_attention_and_mlp_input(
                attended,
                residual,
                self.post_self_attention_layernorm,
                self.pre_mlp_layernorm,
                self.attn_scale,
            )
            if isinstance(self.mlp, M2MoE):
                routed, shared = self.mlp.forward_branches(mlp_input)
                return scaled_residual(
                    routed,
                    x,
                    self.ffn_scale,
                    self.post_mlp_layernorm if self.first else None,
                    shared=shared,
                    shared_scale=self.mlp.shared_scale,
                )
            return scaled_residual(
                self.mlp(mlp_input),
                x,
                self.ffn_scale,
                self.post_mlp_layernorm if self.first else None,
            )
        normalized = self.input_layernorm(x)
        residual = x.float() if self.first else normalized.float()
        x = (
            residual
            + self.post_self_attention_layernorm(
                self.self_attn(normalized, positions, selections)
            )
            * self.attn_scale
        )
        y = self.mlp(self.pre_mlp_layernorm(x))
        return x.float() + self.post_mlp_layernorm(y) * self.ffn_scale


class M2Model(nn.Module):
    def __init__(self, config, hf, vllm_config, prefix):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        with torch.device("meta"):
            oe = hf.M2OverEncoding(config)
        oe.embedding = M2OEEmbedding(oe.offsets, config.oe_n_embed_per_ngram)
        oe.proj = m2_replicated_projection(
            oe.proj.in_features,
            oe.proj.out_features,
            f"{prefix}.over_encoding.proj",
            vllm_config.quant_config,
        )
        self.over_encoding = oe
        owners = hf.indexcache_owners(config)
        targets = {}
        for i, enabled in enumerate(config.isa_layer_pattern):
            if enabled:
                targets.setdefault(owners[i] if owners else i, []).append(i)
        self.layers = nn.ModuleList(
            M2DecoderLayer(
                config,
                hf,
                i,
                targets.get(i, []),
                vllm_config.cache_config,
                f"{prefix}.layers.{i}",
                vllm_config.quant_config,
            )
            for i in range(config.num_hidden_layers)
        )
        for layer in self.layers:
            layer.self_attn.max_model_len = vllm_config.model_config.max_model_len
            layer.self_attn.max_decode_query_len = max_decode_query_len(vllm_config)
        self.norm = M2RMSNorm(config.hidden_size, config.rms_norm_eps)

    def prepare_oe_rows(self, ids, starts, lookback, destination):
        oe = self.over_encoding
        table = oe.embedding
        cpu_ids = ids.cpu().long()
        cpu_lookback = lookback.cpu().long()
        destination.zero_()
        segments, selected = [], []
        offset = 0
        for request in range(len(starts) - 1):
            begin, end = starts[request : request + 2]
            if begin == end:
                continue
            history = cpu_lookback[request].flip(0)
            history = history.masked_fill(history < 0, self.config.oe_pad_token_id)
            tokens = torch.cat((history, cpu_ids[begin:end]))
            segments.append(tokens)
            selected.append(
                torch.arange(offset + history.numel(), offset + tokens.numel())
            )
            offset += tokens.numel()
        if segments:
            # Each segment begins with a full lookback, so no emitted ngram
            # reaches across a request boundary in the concatenated hash pass.
            hashes = oe._ngram_tokens(torch.cat(segments)[None])[
                0, table.first_head : table.first_head + table.local_heads
            ].index_select(1, torch.cat(selected))
            values = nn.functional.embedding(
                hashes.T - table.first_row, table.weight
            ).flatten(1)
            destination[: values.shape[0]].copy_(values)
        return destination

    def encode(self, encoded):
        oe = self.over_encoding
        table = oe.embedding
        if table.group.world_size > 1:
            encoded = table.group.all_gather(encoded, dim=-1)
        return oe.proj(encoded)

    def forward(self, ids, positions, oe_rows):
        x = ((self.embed_tokens(ids) + self.encode(oe_rows)) / math.sqrt(2)).float()
        selections, shortcut = {}, None
        source, target = self.config.shortcut_pairs
        for number, layer in enumerate(self.layers, 1):
            x = layer(x, positions, selections)
            if number == source:
                shortcut = x
            if number == target:
                alpha = self.config.shortcut_alpha
                x = math.sqrt(1 - alpha * alpha) * x + alpha * shortcut
        return self.norm(x)


class M2ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        mc = vllm_config.model_config
        config = mc.hf_config
        if mc.dtype != torch.bfloat16:
            raise ValueError(
                "M2 CUDA requires BF16 activations, including with FP8 weights"
            )
        if not mc.trust_remote_code:
            raise ValueError(
                "M2 needs --trust-remote-code for checkpoint-owned OE/ISA semantics"
            )
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("M2 CUDA bring-up currently supports PP=1")
        pc = vllm_config.parallel_config
        if (
            pc.decode_context_parallel_size != 1
            or pc.prefill_context_parallel_size != 1
        ):
            raise ValueError("M2 CUDA bring-up currently requires PCP=DCP=1")
        if not config.oe_enable or not config.reordered_norm or not config.qk_layernorm:
            raise ValueError("Expected the 261120_ss M2 architecture")
        if (
            config.isa_indexer_block_pool != "mean"
            or config.isa_indexer_per_group_topk
            or config.isa_indexer_block_size != 4
            or not config.isa_indexer_qk_norm
        ):
            raise ValueError(
                "Expected shared-selection, four-token mean-pooled normalized M2 ISA"
            )
        if vllm_config.cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
        ):
            raise ValueError("M2 CUDA supports BF16 or per-tensor E4M3 KV")
        hf_cls = get_class_from_dynamic_module(
            "modeling_m2.M2ForCausalLM", mc.model, revision=mc.revision
        )
        hf = sys.modules[hf_cls.__module__]
        self.model = M2Model(config, hf, vllm_config, maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            config.vocab_size, soft_cap=config.logits_soft_clip
        )
        self.token_lookback_depth = config.oe_max_ngram_size - 1
        self.cache_dtype = vllm_config.cache_config.cache_dtype

    def get_model_state_cls(self):
        from .model_state import M2ModelState

        return M2ModelState

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        oe_rows=None,
        **kwargs,
    ):
        if oe_rows is None:
            raise ValueError("M2 requires V2 model-state OE inputs")
        return self.model(input_ids, positions, oe_rows)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        from .weights import load_m2_weights

        def validated_weights():
            for name, value in weights:
                if self.cache_dtype.startswith("fp8") and name.endswith(".fa_v.scale"):
                    raise ValueError(
                        "Ascend fa_v calibration requires explicit conversion to the "
                        "CUDA cache scheme; refusing to discard its scale"
                    )
                yield name, value

        return load_m2_weights(
            self, validated_weights(), self.model.config.num_local_experts
        )
