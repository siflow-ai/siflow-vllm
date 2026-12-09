# SPDX-License-Identifier: Apache-2.0
"""Checkpoint mappings ported from the Ascend M2 adapter."""

import torch

from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.model_loader.weight_utils import default_weight_loader


def _m2_weight_param(params, target, source, value):
    param = params[target]
    # Default sharded loaders can cast on copy. A cast across this boundary
    # would discard its scale or interpret unscaled BF16 as an FP8 payload.
    if source.endswith((".weight", ".w13_weight", ".w2_weight")) and (
        (value.dtype == torch.float8_e4m3fn) != (param.dtype == torch.float8_e4m3fn)
    ):
        raise ValueError(
            f"{source} ({value.dtype}) is incompatible with {target} ({param.dtype})."
        )
    if source.endswith(("weight_scale", "weight_scale_inv")):
        encoded = (torch.uint8, torch.float8_e8m0fnu)
        if (value.dtype in encoded) != (param.dtype in encoded):
            raise ValueError(
                f"{source}: E8M0 exponent bytes and floating FP8 scales "
                "require matching checkpoint quantization configurations"
            )
    return param


def load_m2_weights(module, weights, num_experts):
    params = dict(module.named_parameters())
    mappings = fused_moe_make_expert_params_mapping(
        module,
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=num_experts,
    )
    expert_map = {key: (dst, idx, shard) for dst, key, idx, shard in mappings}
    fused_expert_shards = {
        "w13_weight": ("w1", "w3"),
        "w13_weight_scale": ("w1", "w3"),
        "w13_weight_scale_inv": ("w1", "w3"),
        "w2_weight": ("w2",),
        "w2_weight_scale": ("w2",),
        "w2_weight_scale_inv": ("w2",),
    }
    loaded = set()
    for name, value in weights:
        if name.startswith("model.mtp."):
            continue
        source = name
        if name == "model.over_encoding.embedding.weight":
            _m2_weight_param(params, name, source, value)
            module.model.over_encoding.embedding.load_table(value)
        elif name.endswith(".fa_v.scale"):
            name = name.removesuffix(".fa_v.scale") + ".attn.v_cache_scale"
            if name not in params:  # This layer keeps its cache in the model dtype.
                continue
            raise ValueError(
                "Ascend fa_v scales require explicit CUDA KV-format conversion"
            )
        elif name.endswith(
            (
                ".fa_q.scale",
                ".fa_k.scale",
                ".fa_q.offset",
                ".fa_k.offset",
                ".fa_v.offset",
            )
        ):
            continue
        elif ".mlp.experts." in name:
            prefix, suffix = name.split(".mlp.", 1)
            fused_name = suffix.removeprefix("experts.routed_experts.")
            if fused_name in fused_expert_shards:
                param = _m2_weight_param(params, name, source, value)
                shard_ids = fused_expert_shards[fused_name]
                if (
                    value.ndim < 2
                    or value.size(0) != num_experts
                    or (len(shard_ids) == 2 and value.size(1) % 2 != 0)
                ):
                    raise ValueError(
                        f"Invalid M2 fused expert tensor {name}: {tuple(value.shape)}"
                    )
                for expert_id, expert_tensor in enumerate(value.unbind(0)):
                    parts = (
                        expert_tensor.chunk(2, dim=0)
                        if len(shard_ids) == 2
                        else (expert_tensor,)
                    )
                    for shard_id, part in zip(shard_ids, parts):
                        param.weight_loader(
                            param, part, name, shard_id=shard_id, expert_id=expert_id
                        )
            else:
                projection, field = suffix.rsplit(".", 1)
                dst, idx, shard = expert_map[projection + "."]
                name = f"{prefix}.mlp.{dst}{field}"
                param = _m2_weight_param(params, name, source, value)
                param.weight_loader(param, value, name, shard_id=shard, expert_id=idx)
        else:
            name = name.replace(
                ".shared_experts.shared_experts.0.", ".shared."
            ).replace(".shared_experts.sink_gate", ".sink_gate")
            for src, dst, shard in (
                ("q_proj", "qkv_proj", "q"),
                ("k_proj", "qkv_proj", "k"),
                ("v_proj", "qkv_proj", "v"),
                ("gate_proj", "gate_up_proj", 0),
                ("up_proj", "gate_up_proj", 1),
            ):
                if f".{src}." in name:
                    name = name.replace(f".{src}.", f".{dst}.")
                    param = _m2_weight_param(params, name, source, value)
                    param.weight_loader(param, value, shard)
                    break
            else:
                param = _m2_weight_param(params, name, source, value)
                getattr(param, "weight_loader", default_weight_loader)(param, value)
        loaded.add(name)
    return loaded
