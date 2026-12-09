# IQuest M2 CUDA bring-up

This adapter targets the exported `261120_ss` M2 checkpoint and vLLM **0.32.0**
(`5df63a7203cdb9328d824a27b682e77c7b9928be`). Load the checkpoint's Python
files with `--trust-remote-code` for configuration and CPU OE hash semantics.
The checkpoint ISA functions are offline correctness oracles, not GPU serving
backends.

## Model and precision

The decoder and weight mappings follow the Ascend M2 adapter: QKV/O tensor
parallelism, expert parallelism through `FusedMoEFactory`, latent routed experts,
shared experts, SiTUGLU, selected-logit-plus-sink routing, cross-layer IndexCache,
and the long residual shortcut. OE tables are sharded by complete hash heads on
CPU, with only lookup results gathered on TP. The native V2 model-state hook
supplies token history and prepares OE rows before model execution, including
chunk boundaries, accepted MTP prefixes and prefix-cache hits. The GPU row buffer
has a stable address for graph replay.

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
export VLLM_USE_FLASHINFER_SAMPLER=0

vllm serve /volume/hisys-share/models/261120_ss \
  --served-model-name m2 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --max-num-batched-tokens 128 --max-num-seqs 4 \
  --gpu-memory-utilization 0.85 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"greedy"}'
```

For native FP8 W8A8 from BF16 weights, add `--quantization fp8_per_tensor`.
This is a new standard FP8 quantization recipe, **not** the Ascend MXFP8 recipe.
The H20 smoke test selected CUTLASS FP8 linears and Triton FP8 MoE. Router,
latent projections, Indexer, OE, norms and residual streams retain their declared
floating-point precision.

## Native W8A16 MXFP8 checkpoint deployment

The `261120_ss-mxfp8-main-projections` export uses native linear names, E4M3
weights and uint8 E8M0 scales per 32 input elements. It leaves activations and
KV in BF16, and excludes Indexer, latent/shared/sink projections and MTP.
Its `quant_tool` metadata is not a vLLM quantization schema. A metadata-only
checkpoint view can expose the same unchanged safetensors through ModelOpt's
`quant_algo="MXFP8"` schema, preserving `exclude_modules`. The MTP adapter's
renamed `layers.88.*` prefix must also be excluded from quantization.

On H20, select `--quantization modelopt_mxfp8 --linear-backend marlin
--moe-backend marlin`. Since this checkpoint's MTP experts remain BF16, set
`"moe_backend":"triton"` inside `--speculative-config` alongside
`"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"greedy"`.
This uses the existing Marlin W8A16 kernels, not online W8A8 requantization.

R550 with the CUDA 12.9 wheels can reject PTX during weight preparation and
runtime. The validated deployment loads NVIDIA's `cuda-compat-12-9` user-space
libraries via a process-local `LD_LIBRARY_PATH`; the host driver is unchanged.
No scale-conversion workaround is required with that runtime. See the
[NVIDIA forward compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html).

Deployment configuration and results are saved under
`/volume/hisys-share/alan/codex/m2-vllm-cuda-mxfp8-mtp1-20261208/`.

## Per-matrix E4M3 W8A16 exports

The `quant_tool` loader accepts the following **ordinary FP8**, weight-only
contract directly, without converting its JSON to ModelOpt MXFP8:

```json
{
  "quant_method": "quant_tool",
  "quant_algo": "MIXED_PRECISION",
  "activation_quantization": false,
  "kv_cache_quant_algo": null,
  "quantized_layers": {
    "model.layers.0.mlp.gate_proj": {
      "quant_algo": "W8A16_FP8",
      "weight_name": "model.layers.0.mlp.gate_proj.weight",
      "weight_scale": "model.layers.0.mlp.gate_proj.weight_scale",
      "scale_granularity": "tensor",
      "scale_dtype": "float32",
      "native_layout": true
    }
  }
}
```

List every quantized matrix by its checkpoint module name; each weight is
E4M3 `[N,K]` and each `weight_scale` is an FP32 scalar. No `input_scale` is
created, and activations stay BF16. Unlisted modules keep their existing
floating-point precision. QKV and gate/up fused groups must be entirely FP8
or entirely unquantized; all routed matrices in a given MoE layer must also
share the same precision. Independent gate/up and Q/K/V scale values are
preserved without merging scales or requantizing the weight payload.

This includes QKV/O, dense/shared/routed experts, latent projections, optional
Indexer projections, OE projection and the learned MTP block/`eh_proj`.
Router/sink gate computation stays FP32 and OE tables stay on CPU. The MTP
metadata is remapped from checkpoint names to native draft-layer names.
Embedding tables and the LM head are not part of this weight-only export.
KV cache dtype is selected independently with `--kv-cache-dtype`.

On H20 use `--quantization quant_tool --linear-backend marlin` with the native
MoE selector (`--moe-backend auto`, which selects Marlin for this export), or
explicitly choose `marlin` when all routed layers are quantized. Hopper
auto-selection of Humming failed JIT compilation in the test environment; the
override is local to this weight-only method. The same applies to the draft model's
`moe_backend`: use `auto` if its routed experts remain BF16. Native Marlin
repacks weights once at load time and performs weight-only execution in both
prefill and decode. It does not turn this recipe into W8A8.

**Numerical detail:** the checkpoint's scales are loaded as FP32, but native
Marlin converts its internal scale representation to the activation dtype.
Thus arbitrary FP32 scales can incur BF16 rounding; this is not a promise of
FP32 scale arithmetic. Weight-only format support does not establish full-model
accuracy or performance on a new checkpoint.

## CUDA Graph and MTP

`FULL_DECODE_ONLY` captures the complete decode/verification model forward.
Prefill stays eager. Decode uses paged Triton kernels: FP32 QK, softmax, and PV
accumulation; SWA rounds probabilities to BF16 before PV, while Sparse preserves
the exported FP32 PV and external sink correction. Indexer mean keys retain the
BF16 mean rounding, FP32 variance reduction, BF16 reciprocal/product
rounding, and BF16 indexer RoPE with FP32 phase arithmetic.
Invalid future pool tiles write only `-inf`, so a large configured context does
not require normalizing nonexistent keys. FlashInfer CUDA Top-K followed by Triton stable ordering implements the
checkpoint canonical block selection, including fixed prefix/suffix blocks and
ascending block-ID ties. Eager score capacities use length buckets; request
counts are runtime arguments, avoiding a new specialization at each mixed step. CPU metadata reads are confined to eager prefill and
the model-state OE preprocessing.

MTP uses vLLM's native serial proposer/verifier. The checkpoint has one learned
predictor, reused for multiple steps. `num_speculative_tokens` controls the
number of steps; top1 uses `draft_sample_method="greedy"`. Validated cases cover
1/3/5 steps, rejection and full-acceptance paths, prefix reuse, TP8/EP8, and
actual `FULL` runtime selections. Target sampling parameters remain client
controlled. The predictor preserves the Ascend adapter's normalized feedback
contract. These functional tests do not establish AIME accuracy or MTP quality.

For four concurrent requests, capture sizes must cover both the one-token draft
decode and `(steps + 1)` target verification batches. The example uses three
steps. For five steps, use `[1,2,4,6,12,24]`. To disable both features, omit the
speculative config and use `--enforce-eager`.

## Native prefill and decode backends

GPU attention and Indexer execution use native CUDA/Triton kernels in prefill,
decode and mixed steps. HF attention and Torch eager score/softmax/PV loops are
only offline references.

| Component | Backend |
|---|---|
| SWA prefill/mixed | Tiled paged Triton with BF16 P/PV and learned sink keys |
| SWA decode | Paged Triton with inclusive window and learned sink keys |
| Sparse prefill/mixed, supported BF16 cache | FlashInfer SIMT, FP32 output and external sink correction before BF16 store |
| Sparse decode and fallback | Paged Triton preserving FP32 probabilities/PV and external sink correction |
| Global/MTP prefill, head size at least 64 | FlashInfer FA3 with sink keys prepended, zero sink values, bottom-right causal alignment |
| Global/MTP decode and small test heads | Paged Triton |
| Indexer projections | vLLM ReplicatedLinear, BF16 |
| Indexer query transform and four-token mean/key scores | Fused Triton |
| Indexer Top-K | FlashInfer stable CUDA Top-K plus Triton ordering/expansion |
| Norm, RoPE and sink routing | Rounding-preserving Triton |
| Quantized linears/experts | Existing Marlin for decode; native BF16 GEMMs for large batches, dequantizing the same checkpoint values |
| BF16 MTP experts | Existing vLLM Triton FusedMoE |

The FlashInfer prefill helper also supports an FA2 custom-mask SWA path for
comparison. The current helper gathers full history; its tested wrapper is
slower than paged Triton. This does not rule out a faster FA2 adapter that trims
KV to the chunk plus its left window, or uses a paged wrapper. FA3 supports ordinary causal attention on the H20 environment but rejects
the tested custom SWA mask. M2 Sparse is GQA with head size 128, not DeepSeek's
512/576-wide Sparse MLA, and requires FP32 P/PV; those kernels are not drop-in
replacements. Changing P to BF16 to call FA is not part of this adaptation.
FlashInfer's separate SIMT decode code does use FP32 probability/value
accumulation and exposes an FP32 output option. That is a further reuse
backend for eager prefill and mixed steps. Graph decode still requires a graph-safe mapping from M2's four-token selected blocks
to paged KV (including partial final blocks) and sink correction before the BF16
cast. It is not interchangeable with the FA2/FA3 tensor-core prefill API.

FlashInfer JIT requires a matching CUDA compiler. The validated runtime uses
CUDA 12.9 NVCC and curand headers; the image's CUDA 12.3 compiler rejects the
current FlashInfer compiler flags. Compile and warm up before benchmarking.

## Current limits

Full-history raw Indexer keys and full-history main KV are retained, including
SWA layers; memory and performance do not represent the Ascend short-tail/pool
implementation. PP, PCP and DCP require size one. Graph validation covers BF16
and native MXFP8 weights with BF16 KV. FP8 KV mixed-step kernels have numerical
tests, but the full-model FP8 KV graph guard remains in place. PD transfer and
long-form model accuracy are not validated.

FP8 weights and FP8 KV are separate settings. Ascend `fa_v` calibration must be explicitly converted
before using CUDA FP8 KV; the loader refuses to silently discard that scale.

## Tests

`tests/models/language/generation/test_iquest_m2.py` checks norm precision,
router sink semantics, the inclusive SWA boundary, multiple sink keys, and sink normalization.
`test_iquest_m2_decode.py` additionally checks MTP configuration, capture/replay
with changing GPU metadata, partial four-token pools, strided Indexer heads,
and a 128K configured capacity over a short prefix. Integration artifacts for the
private checkpoint are under:

`/volume/hisys-share/alan/codex/m2-vllm-cuda-graph-mtp-20261208/`

`test_iquest_m2_cuda.py` checks strided QKV norms, long-position rotary,
canonical fixed/tied block selection, valid router IDs for graph warmup NaNs,
and native/byte FP8 KV with mixed requests. Backend validation and performance
artifacts are under:

`/volume/hisys-share/alan/codex/m2-cuda-attention-backends-20261209/`

## H20 throughput experiments

`tools/iquest_m2/flashinfer-fp32-output.patch` records the two changes needed
with FlashInfer 0.7.0.post1 to expose FP32 SIMT output and compile generic
512-bit copy instantiations. Apply against that dependency package, then warm
its JIT kernels before measurement. Without FP32-output capability, Sparse
attention retains the native Triton fallback. Tensor-core attention with BF16
probabilities is not used for Sparse attention.

M2 retains the original checkpoint FP8 tensors alongside the Marlin packed
layout. Small batches use the existing Marlin W8A16 backend. Large batches
use a fused FP8/E8M0-to-BF16 conversion and native BF16 cuBLAS/Triton MoE;
activations and KV remain BF16, without extra activation quantization. The
MoE switch is 16384 tokens; the linear switch is 1024 tokens. These are local
H20 crossover measurements, not device-independent tuning. EPLB is excluded
from the hybrid expert path because its retained checkpoint layout would
also need to participate in expert rebalancing. Other quantization methods
are unchanged. These paths require disabling BF16 reduced-precision GEMM
reductions when reproducing the FP32-accumulation measurements.

The SiTU local-route kernel skips remote EP rows only when the native MoE
GEMMs also skip them, and only for BF16 inputs with int32 route metadata.
Its arithmetic matches the existing CUDA SiTU activation; unsupported cases
retain that operator. The test runtime loads an isolated build of the new
operator; standard builds compile the registered operator into `_C`.

Current artifacts and intermediate results are in:
`/volume/hisys-share/alan/codex/m2-cuda-throughput-300-20261209/`.
A short-output warmup or a component microbenchmark does not establish the
32-request, 32K-input/1K-output overall throughput target.


For single-node TP, eager Indexer batches of at least 2048 query rows are
partitioned by row. Each query still computes all its Indexer heads, including
its causal partial pool; selected token IDs are all-gathered in original row
order. Small batches and graph decode retain the replicated path. Empty rank
contributions are padded without launching a zero-row Top-K kernel.

The same measured 2048-row threshold partitions the replicated MoE gate,
latent input projection and latent output projection. Native all-gathers restore
full tensors before expert routing and after the output projection. FP32 gate
GEMMs, BF16 latent GEMMs, expert placement, expert kernels, shared-expert TP and
checkpoint mappings remain unchanged. This is local row partitioning of dense
projections; it does not enable the DP-oriented sequence-parallel MoE dispatcher.
FP32 accumulation order can differ with GEMM batch shape: tests record numerical
error and routing agreement, in addition to TP8/MTP graph generation checks.
The optimization is conservatively disabled across nodes.

Compact query queues use a fixed tile vector and a GPU loop over actual request
lengths. Request counts are runtime values. This avoids recompiling the queue
builder as mixed-step chunk lengths shrink. Graph capture includes queue reset
and rebuild so replay may change request boundaries.

BF16 Raw Indexer cache uses its otherwise unused V region for completed pooled
keys, at the first token of each four-token group. Raw K stays unchanged for
causal partial groups. Only groups completed by the current queries are updated;
physical page copies, prefix reuse and speculative rewrites carry or refresh the
pooled state. This adds no KV allocation. The general pool builder remains the
fallback for other cache formats and the independent test oracle.

Large-query TP selection transports the 544 canonical block starts rather than
2176 expanded token IDs. Each rank expands the gathered starts using the original
positions, lengths and sentinel; selected token ordering is unchanged.

Hybrid FP8 weight dequantization checks E8M0 scales once while loading. Exponents
10 through 246 permit an exact normal-range FP32 multiplication before the BF16
store. The general integer rounding path handles all other exponents, including
BF16 subnormals and overflow. Tests cover every FP8 payload in both paths.

Sparse graph decode uses online FP32 probabilities and FP32 PV accumulation,
followed by the original FP32 external sink correction. It never casts P to
BF16. Small batches split the selected keys to improve GPU occupancy. Component
checks include an independent FP32 oracle, dynamic graph metadata and padded
rows. TP8/MTP1 and TP8/MTP3 graph generation match the saved tiny-model baseline.

SWA declares its per-layer sliding window to the native KV manager. The cache
window is `left_window + 1`, matching M2's inclusive left boundary and current
token. Native hybrid-cache grouping, page retirement and speculative tail
retention are reused; the attention kernel's visibility rule is unchanged.
Full Sparse, Raw Indexer and global MTP caches retain their complete history.
TP8/MTP1 and MTP3 graph checks retain exact saved greedy outputs after enabling
native SWA page retirement.

Large BF16-KV Sparse prefills can use lossless probability triplets. The online
FP32 exponentials are rescaled by `2**32` and represented by three BF16 terms;
their sum retains every FP32 probability mantissa bit, including subnormals.
Three BF16 MMA products accumulate in FP32, followed by FP32 normalization and
the existing FP32 sink correction. Q/K/V rescaling also keeps MMA operands normal.
There is no activation quantization or TF32 arithmetic in this path.

A GPU bit-range check accepts Q/K magnitudes through `2**24` and V through
`2**48`, keeping all scaled products finite. Extreme or non-finite inputs use
the original FP32 kernel without host synchronization. The fallback reuses the
same per-query implementation as regular paged attention. Normalization uses
round-to-nearest FP32 division so tiny BF16 values remain representable.

The measured H20 configuration uses 128 selected tokens per tile, four warps,
three pipeline stages, and at least 256 query rows. At 16 requests with 32K
history and 8192 queries, the guarded component takes 4.42 ms versus 7.75 ms for
FlashInfer SIMT. This is a component measurement, not end-to-end throughput.
Pre-store FP32 results are checked against an independent FP32 oracle; final
BF16 rounding is checked separately. Representative exponents exhaust every
FP32 mantissa, and out-of-domain fallback outputs match the legacy kernel.

Selection kernels do not specialize on position-pointer alignment. TP row
slicing can shift an int64 position pointer by eight bytes; this does not change
its semantics. Request counts remain runtime values, and fixed-score masking
uses the final query offset directly rather than finding an unused request ID.
