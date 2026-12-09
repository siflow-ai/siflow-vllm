# SPDX-License-Identifier: Apache-2.0
"""Serial M2 MTP, using vLLM's native multi-step MTP proposer and verifier."""

import sys
from copy import copy

import torch
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    WeightsMapper,
    get_draft_quant_config,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.v1.attention.backend import max_decode_query_len

from .model import M2DecoderLayer, M2ForCausalLM, m2_replicated_projection
from .ops import M2RMSNorm
from .weights import load_m2_weights


class M2MTP(nn.Module):
    packed_modules_mapping = M2ForCausalLM.packed_modules_mapping
    has_own_embed_tokens = True
    has_own_lm_head = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        spec = vllm_config.speculative_config
        if spec.method != "mtp" or spec.parallel_drafting:
            raise ValueError("M2 MTP requires serial method=mtp (top1)")
        mc = spec.target_model_config
        self.config = cfg = mc.hf_config
        if cfg.mtp_num_layers != 1:
            raise ValueError("Expected one M2 MTP checkpoint layer")
        hf_cls = get_class_from_dynamic_module(
            "modeling_m2.M2ForCausalLM", mc.model, revision=mc.revision
        )
        hf = sys.modules[hf_cls.__module__]
        self.model = nn.Module()
        self.model.embed_tokens = VocabParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size, prefix=maybe_prefix(prefix, "embed_tokens")
        )
        self.enorm = M2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hnorm = M2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        block_config = copy(cfg)
        block_config.isa = False
        quant = get_draft_quant_config(vllm_config)
        if quant is not None:
            quant.packed_modules_mapping = self.packed_modules_mapping.copy()
            if quant.get_name() == "quant_tool":
                quant.apply_vllm_mapper(
                    WeightsMapper(
                        orig_to_new_prefix={
                            "model.mtp.layers.0.model_layer.": maybe_prefix(
                                prefix, f"layers.{cfg.num_hidden_layers}."
                            ),
                            "model.mtp.layers.0.": maybe_prefix(prefix, ""),
                        }
                    )
                )
        self.eh_proj = m2_replicated_projection(
            cfg.hidden_size * 2, cfg.hidden_size, maybe_prefix(prefix, "eh_proj"), quant
        )
        layer = M2DecoderLayer(
            block_config,
            hf,
            0,
            [],
            copy(vllm_config.cache_config),
            maybe_prefix(prefix, f"layers.{cfg.num_hidden_layers}"),
            quant,
            mtp=True,
        )
        layer.self_attn.max_model_len = mc.max_model_len
        layer.self_attn.max_decode_query_len = max_decode_query_len(vllm_config)
        self.layers = nn.ModuleDict({str(cfg.num_hidden_layers): layer})
        self.final_layernorm = M2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = ParallelLMHead(
            cfg.vocab_size, cfg.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        self.logits_processor = LogitsProcessor(
            cfg.vocab_size, soft_cap=cfg.logits_soft_clip
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], cfg.hidden_size
        )

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx=0,
    ):
        embeds = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        fused = self.eh_proj(
            torch.cat((self.enorm(embeds), self.hnorm(hidden_states)), -1)
        )
        hidden = self.layers[str(self.config.num_hidden_layers)](fused, positions, {})
        normalized = self.final_layernorm(hidden)
        # Preserve the existing M2 adapter's normalized feedback contract.
        return normalized, normalized

    def compute_logits(self, hidden_states, spec_step_idx=0):
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states):
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def load_weights(self, weights):
        def draft_weights():
            for name, value in weights:
                if name in ("model.embed_tokens.weight", "lm_head.weight"):
                    yield name, value
                elif name.startswith("model.mtp.layers.0."):
                    name = name.removeprefix("model.mtp.layers.0.")
                    yield (
                        name.replace(
                            "model_layer.", f"layers.{self.config.num_hidden_layers}."
                        ),
                        value,
                    )

        return load_m2_weights(self, draft_weights(), self.config.num_local_experts)
