# IQuest M2 CUDA bring-up

This adapter targets the exported `261120_ss` M2 checkpoint and vLLM **0.32.0**
(`5df63a7203cdb9328d824a27b682e77c7b9928be`). Load the checkpoint's Python
files with `--trust-remote-code`; its OE hash and ISA reference functions remain
the authority for those operations.

## Model and precision

The decoder and weight mappings follow the Ascend M2 adapter: QKV/O tensor
parallelism, expert parallelism through `FusedMoEFactory`, latent routed experts,
shared experts, SiTUGLU, selected-logit-plus-sink routing, cross-layer IndexCache,
and the long residual shortcut. OE tables are sharded by complete hash heads on
CPU, with only lookup results gathered on TP. The native V2 model-state hook
supplies token history for OE after chunk boundaries and prefix-cache hits.

Input/post-attention RMSNorm honor `rmsnorm_keep_fp32`; main Q/K RoPE runs before
the final BF16 cast. The adapter does not introduce a Q/K clamp merely because
`qk_layernorm_clip_value` appears in config: the supplied HF forward does not
apply that field. SWA includes the left-boundary key (`distance <= 512`).

## Deployment

Use an isolated Python 3.12 environment with `vllm==0.32.0+cu129` and the matching
CUDA 12.9 PyTorch wheel. Driver R550 passed basic BF16, FP8 and Triton execution
on the test H20 nodes; that check does not establish compatibility for every
optional JIT backend. In the supplied CUDA 12.3 image, FlashInfer's communication
JIT fails, so use the existing custom/NCCL collectives during bring-up:

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0

vllm serve /volume/hisys-share/models/261120_ss \
  --served-model-name m2 \
  --trust-remote-code --dtype bfloat16 --enforce-eager \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 4096 --max-num-batched-tokens 128 --max-num-seqs 4 \
  --gpu-memory-utilization 0.85
```

For native FP8 W8A8 from BF16 weights, add `--quantization fp8_per_tensor`.
This is a new standard FP8 quantization recipe, **not** the Ascend MXFP8 recipe.
The H20 smoke test selected CUTLASS FP8 linears and Triton FP8 MoE. Router,
latent projections, Indexer, OE, norms and residual streams retain their declared
floating-point precision.

## Current limits

This first implementation prioritizes numerical bring-up. Attention uses
scheduler-owned paged KV and the HF ISA oracle, with bounded query tiles. It
requires eager mode and V2 model runner; MTP, graphs, PP and context parallelism
are explicitly rejected. Full-history raw Indexer keys and full-history main
KV are retained in this initial reference backend, including SWA layers; its
memory and performance do not represent the optimized Ascend short-tail/pool
implementation. PD transfer and production performance are not validated.

FP8 weights and FP8 KV are separate settings. Ascend `fa_v` calibration must be explicitly converted
before using CUDA FP8 KV; the loader refuses to silently discard that scale.

## Tests

`tests/models/language/generation/test_iquest_m2.py` checks norm precision,
router sink semantics, the inclusive SWA boundary, multiple sink keys, and sink normalization. Integration artifacts for the
private checkpoint are under:

`/volume/hisys-share/alan/codex/m2-vllm-cuda-20261208/`
