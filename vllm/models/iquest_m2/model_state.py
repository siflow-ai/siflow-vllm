# SPDX-License-Identifier: Apache-2.0
"""Supply OE with scheduler-owned token history across chunks and prefix hits."""

import torch

from vllm.models.deepseek_v41.nvidia.model_state import _gather_lookback_kernel
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class M2ModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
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
        result["lookback_token_ids"] = self.lookback
        return result

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        result = super().prepare_dummy_inputs(num_reqs, num_tokens)
        self.lookback.fill_(-1)
        result["lookback_token_ids"] = self.lookback
        return result
