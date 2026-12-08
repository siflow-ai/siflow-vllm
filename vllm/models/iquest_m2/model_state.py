# SPDX-License-Identifier: Apache-2.0
"""Supply OE with scheduler-owned token history across chunks and prefix hits."""

import torch

from vllm.models.deepseek_v41.nvidia.model_state import _gather_lookback_kernel
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class M2ModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.backbone = model.model
        table = self.backbone.over_encoding.embedding
        self.oe_rows = torch.zeros(
            self.max_num_tokens,
            table.local_heads * table.weight.shape[1],
            dtype=vllm_config.model_config.dtype,
            device=device,
        )
        self.oe_cpu_rows = torch.empty(
            self.oe_rows.shape,
            dtype=vllm_config.model_config.dtype,
            device="cpu",
            pin_memory=True,
        )
        self.oe_copy_done = torch.cuda.Event()
        self.oe_copy_inflight = False
        depth = model.token_lookback_depth
        self.lookback = torch.full(
            (self.max_num_reqs, depth), -1, device=device, dtype=torch.int32
        )

    def prepare_inputs(self, input_batch, req_states):
        result = super().prepare_inputs(input_batch, req_states)
        _gather_lookback_kernel[(self.lookback.shape[0],)](
            self.lookback,
            input_batch.idx_mapping,
            req_states.num_computed_tokens.gpu,
            req_states.all_token_ids.gpu,
            req_states.all_token_ids.gpu.stride(0),
            input_batch.idx_mapping.shape[0],
            DEPTH=self.lookback.shape[1],
            BLOCK_DEPTH=triton.next_power_of_2(self.lookback.shape[1]),
        )
        rows = self.oe_rows[: input_batch.num_tokens_after_padding]
        cpu_rows = self.oe_cpu_rows[: input_batch.num_tokens_after_padding]
        starts = input_batch.query_start_loc.cpu().tolist()
        if self.oe_copy_inflight:
            self.oe_copy_done.synchronize()
        self.backbone.prepare_oe_rows(
            input_batch.input_ids, starts, self.lookback, cpu_rows
        )
        rows.copy_(cpu_rows, non_blocking=True)
        self.oe_copy_done.record()
        self.oe_copy_inflight = True
        result["oe_rows"] = rows
        return result

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        result = super().prepare_dummy_inputs(num_reqs, num_tokens)
        self.lookback.fill_(-1)
        self.oe_rows.zero_()
        result["oe_rows"] = self.oe_rows[:num_tokens]
        return result
