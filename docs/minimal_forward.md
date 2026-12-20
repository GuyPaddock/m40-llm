# Minimal Forward Path

Full-layer CUDA decode on Tesla M40 covers TinyLlama F16 and the
Qwen2.5-3B Q8_0 checkpoint in the [native admission protocol](experiments/2026-12-11-maxwell-integration/native/README.md).
This note describes the standard one-token forward path.

## What Runs On Device

- Embedding row load to an FP32 device buffer.
- Weighted RMSNorm, RoPE, residual adds, and SwiGLU/gated MLP activation.
- Q/K/V, output, MLP gate/up, MLP down, and lm_head projection GEMMs.
- FP32 K/V projection append into the FP16 KV cache.
- Last-token attention against the KV cache.
- Reusable CUDA forward workspace for per-layer scratch and full-layer ping-pong buffers.

## Dense head128 attention

Only the literal value `M40LLM_LONG_CONTEXT_ATTENTION=1` enables
the shared dot products for last-token dense GQA at width 128.
Lengths through 8,192 keep the original reduction. The new kernel
uses one 128-thread block per query head and preserves the scalar
dot, denominator and value accumulation order. Above 8,448 the
generic scalar fallback still applies. No additional global
workspace is allocated. Other head widths, compressed history and
packed multi-request attention keep their existing behavior.

Set the flag before capture. Graphs retain their captured policy
and guard each node using the live device length, including invalid
lengths. The flag does not enable graph execution. The long-context
test concerns one resident Qwen model and an explicit historical
sequence. It does not promise a deadline for CLI or HTTP requests.

## Native Q8_0 projections

The loader checks tensor extents before upload. The standard layer mapper
accepts Q8_0 matrices in GGUF order `[K, N]`, with K the input width.
Each output column occupies `(K / 32) * 34` bytes. Each block contains
one FP16 scale and 32 signed bytes. K must be divisible by 32 and the
offset must be two-byte aligned. A partial final block in a raw CUDA
fixture does not make a ragged GGUF projection valid.

Both projection wrappers in `src/infer/gemm.rs` validate mapped Q8_0
weights before considering F16 materialization. They reject conflicting
aliases and mismatched dimensions. CUDA dequantizes into the FP32
accumulation. For one input row, each thread processes whole Q8 blocks
before a shared-memory reduction. The launch uses 128 threads through
128 blocks per column and 256 above that. Multirow kernels accumulate
in a different order. Establish exact row parity separately before
using them for speculative verification.

`LoadedModel::map_lm_head` checks `output.weight`, `lm_head.weight` and
`output` in that order. A present but invalid dedicated head produces
an error. In its absence the device projection can use tied F16 or Q8_0
embeddings in `[d_model, vocab]` order. A successful embedding row
lookup alone does not establish that the layout can serve as a head.
For the native Q8 path the prefill stream waits for decode to finish
producing the hidden vector. The host reads full FP32 logits after
prefill synchronization.

## Optional Q8 execution

Use either switch alone or both with the standard Q8_0 Qwen path.
Both are off by default. The [qualification](experiments/2026-12-11-maxwell-integration/prepared-q8/results.md)
covers greedy single-request inference. Keep KV policy independent.

* `M40LLM_Q8_EXECUTION_WEIGHTS=split` requests a second representation
  at load time. The loader requires sm_52, NVCC, device weights and
  valid Q8_0 down matrices for all layers. Use `off` or `0` to disable.
  `M40LLM_Q8_EXECUTION_FAMILIES=down` selects only down. The default
  `all` currently means the same. Vocabulary and mixed selections fail.
  `M40LLM_Q8_EXECUTION_BUDGET_MB` defaults to 6144 MiB and covers
  only the new planes. Qwen2.5-3B needs at least 823 MiB. Invalid
  selections, failed uploads and insufficient budgets return errors.
  Single rows reuse checked planes. Multirow operations and other
  families retain native weights. The original GGUF remains resident.
* `M40LLM_CUDA_GREEDY_ARGMAX=1` permits a four-byte token read after
  prompt processing in ordinary generation. It requires top-k one, a
  Q8_0 output head, no explicit temperature or top-p, and no logits
  logging, comparison or tracing. A nonfinite value or earlier logit
  within 0.00001 of the maximum requests the full host sampler. This
  preserves stable ordering when rounded softmax probabilities tie.
  The separate streaming and batched samplers remain unchanged.

The GGUF constructor initializes the cache. CUDA callers constructing
`LoadedModel` literals must add `q8_execution: Default::default()`.
`CudaContext::memcpy_h2d` now waits for transfer completion. Callers
must still finish any previous use of a destination before overwriting it.

## Current Limits

- Batch size is still effectively one request for the optimized decode path.
- GGUF F16 projection weights use the dedicated GGUF-layout CUDA GEMM kernel; set
  `M40LLM_GEMM_LOG=1` to print backend selection.
- Dense GQA last-token attention specializes head dimensions 64 and 128
  through 8,192 active positions. Longer sequences use the scalar
  fallback. Set `M40LLM_ATTN_LOG=1` to print backend selection.
- `M40LLM_TIMING_LOG=1` prints per-layer decode timings for profiling. Recent
  TinyLlama profiles show projection and norm calls dominate short-context decode.

## Guardrails

- `tests/forward_parity_toy.rs` validates toy forward parity against a CPU reference.
- `tests/forward_with_layer_smoke.rs` checks CUDA forward execution and workspace reuse.
- `tests/q8_output.rs` covers dedicated and tied output projections.
- `tests/q8_generation_canary.rs` checks the Qwen checkpoint with dense
  and default KV. It runs only when explicitly selected with the model.
- `tests/cuda_weight_lifetime.rs` checks final-owner allocation accounting.
  The tracked byte count excludes separately managed KV and driver memory.
- `tests/attention_parity_cuda_grid.rs` protects last-token attention and GQA behavior.
- `tests/server_smoke.rs` exercises the full-layer `/generate` server path.
- `m40-llm generate ... --require-sm52` exercises the shared non-streaming decode path from the CLI.
