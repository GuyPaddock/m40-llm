# m40-llm

M40-LLM is a Rust and CUDA inference engine for the Tesla M40
(Maxwell `sm_52`). It runs GGUF models with FP16 and Q8_0 weights,
FP32 computation, optional cuBLAS and an optional HTTP `/generate` server.

## What It Is

- Single-GPU runtime focused on NVIDIA Tesla M40.
- GGUF model loading with CUDA forward/decode paths.
- C FFI symbols under the `m40llm_*` prefix.
- Native F16 and Q8_0 projections with FP32 accumulation on Maxwell.
- CLI generation and optional HTTP server.
- Experimental long-context KV compression and batching work. The current
  preferred experimental KV path is direct FP16-K/q4-V exact-old retrieval with
  plain top-k block selection; see [`docs/kv_compression.md`](docs/kv_compression.md).

This is for M40 owners and researchers who want an M40-first runtime rather
than a broad portability layer. It aims to be faster than generic runtimes on
this specific card by exploiting stable sm_52 constraints.

## How It Compares

- vs ollama: m40-llm competes directly on Tesla M40 by specializing kernels,
  layouts, and decode-path optimizations for Maxwell.
- vs vLLM: vLLM is excellent on modern GPUs, but its main acceleration paths are
  not practical on M40. m40-llm is designed to set up and run on sm_52.
- vs llama.cpp: llama.cpp is much more portable, but many of its fastest GPU
  paths target newer hardware. m40-llm trades portability for M40-specific
  optimization.

## Quick Start

Use the project dev environment when possible:

```bash
source scripts/dev-env.sh
```

Build without CUDA:

```bash
cargo build --no-default-features
```

Build with CUDA:

```bash
M40LLM_ENABLE_CUBLAS=1 cargo build --features cuda
```

Run one CLI generation:

```bash
M40LLM_ENABLE_CUBLAS=1 cargo run \
  --features cuda \
  -- generate path/to/model.gguf "Hello" \
  --max-tokens 16 \
  --top-k 1 \
  --require-sm52
```

Run the HTTP server:

```bash
M40LLM_ENABLE_CUBLAS=1 cargo run \
  --features cuda,server \
  -- run path/to/model.gguf \
  --addr 0.0.0.0:58439
```

Send a request:

```bash
curl -sS -X POST http://127.0.0.1:58439/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8,"temperature":1.0,"top_k":1}'
```

CLI and server responses contain generated text only; they do not echo the
prompt. `max_tokens` counts generated token IDs, not decoded characters.

## CUDA Toolchain

CUDA builds require `nvcc`. The build compiles kernels for `sm_52` and embeds
`compute_52` PTX. cuBLAS is enabled only when `M40LLM_ENABLE_CUBLAS=1` is set
and the headers/libraries are found.

If micromamba is available, this creates the recommended CUDA toolchain without
requiring a system CUDA install:

```bash
micromamba create -y -n m40-llm -c conda-forge -c nvidia/label/cuda-12.4.1 \
  cuda-nvcc=12.4.99 cuda-cudart=12.4.99 cuda-cudart-dev=12.4.99 \
  libcublas=12.4.5.8 libcublas-dev=12.4.5.8

micromamba run -n m40-llm env M40LLM_ENABLE_CUBLAS=1 \
  cargo build --features cuda
```

`scripts/dev-env.sh` is the preferred local entrypoint once configured.

## Cargo Features

- `cuda`: builds CUDA kernels and enables GPU runtime paths.
- `server`: includes the HTTP server entrypoint and `/generate` route.

Common checks:

```bash
cargo test --no-default-features
M40LLM_ENABLE_CUBLAS=1 cargo test --features cuda
M40LLM_ENABLE_CUBLAS=1 cargo test --features cuda,server
```

Some CUDA tests require an actual sm_52 device and will skip when unavailable.

## Generation Notes

Prompt formatting defaults to `--prompt-format auto`. For Llama 3 GGUF files
using `tokenizer.ggml.model=gpt2` and `tokenizer.ggml.pre=llama-bpe`, auto mode
wraps unformatted prompts in the Llama 3 chat template. Use
`--prompt-format raw` for already-formatted prompts or
`--prompt-format llama3-chat` to force that wrapper.

Qwen2/Qwen2.5 GGUF files are recognized through `qwen2.*` metadata and Qwen
tokenizer markers. Auto prompt formatting wraps unformatted Qwen prompts in the
ChatML-style `<|im_start|>` / `<|im_end|>` template; use
`--prompt-format qwen-chat` to force that wrapper.
The Qwen path uses the Qwen2 `tiktoken` encoding and maps optional Q/K/V
attention biases found in Qwen2.5 GGUF files. It also uses Qwen/NeoX
split-half RoPE layout instead of the adjacent-pair Llama layout.
`Qwen2.5-3B-Instruct-f16.gguf` has basic CUDA generation canaries on Tesla M40;
raw prompt output has been checked against an Ollama oracle for the same GGUF,
and long-context KV quality validation now has the required head_dim=128 kernel
support for dense packed prefill and direct FP16-K/q4-V exact-old retrieval.
The long-context quality harness also supports
`M40LLM_KV_RETRIEVAL_PROMPT_STYLE=default|qwen-strict|qwen-fewshot|qwen-natural`
so Qwen retrieval prompts can be validated against dense `off` before
interpreting compressed-KV rows.

Host sampling supports greedy, top-k, top-p, temperature, and deterministic RNG
paths. The normal CUDA path keeps full-layer decode on device and copies logits
back for host sampling.

### Qwen2.5-3B Q8_0

The standard CUDA path reads Q8_0 projection weights directly from their
GGUF blocks. Tensor metadata selects this path automatically. It works
with cuBLAS enabled or disabled and needs no prepared copy of the weights.
The KV format is a separate choice. Use `--kv-compress-mode off` for dense
FP16 KV. The default for this model remains block selection.

The [native Q8 protocol](docs/experiments/2026-12-11-maxwell-integration/native/README.md)
identifies the exact checkpoint and generation settings. The
[M40 canary](tests/q8_generation_canary.rs) checks all 36 layers, the
tied vocabulary projection and repeatable greedy output in both cache
modes. Its short arithmetic prompt cannot establish long-context answer
quality or serving throughput.

Two [optional Q8 settings](docs/minimal_forward.md#optional-q8-execution)
can be used independently. With `--top-k 1` and no explicit temperature
or top-p, set `M40LLM_CUDA_GREEDY_ARGMAX=1` for guarded token readback.
Set `M40LLM_Q8_EXECUTION_WEIGHTS=split` and
`M40LLM_Q8_EXECUTION_FAMILIES=down` to prepare down projections.
Allow an extra 823 MiB of GPU memory and about ten seconds of startup
on the [tested checkpoint and host](docs/experiments/2026-12-11-maxwell-integration/prepared-q8/results.md).
Both options default to off.

To use the [joint FFN](docs/experiments/2026-12-11-maxwell-integration/compound-q8/results.md)
with prepared down, also set `M40LLM_Q8_FFN_KERNEL=joint-shared-scales-128`
and allow a total preparation budget of at least 2,468 MiB. In the
single-request M40 comparison with guarded readback, throughput rose
from 9.15 to 11.31 tokens/s and sampled peak GPU memory rose from
4,933 to 6,580 MiB. Omit the kernel setting for the original behavior.

For dense FP16 KV, `M40LLM_LONG_CONTEXT_ATTENTION=1` opts into an
exact head128 kernel from 8,193 through 8,448 positions. The flag
defaults to off. It does not change the cache format, context limit
or earlier prefill work. Use it with `--kv-compress-mode off`.
See the [dispatch limits](docs/minimal_forward.md#dense-head128-attention)
and [M40 evidence](https://github.com/GuyPaddock/m40-llm/blob/ea2713f3a9f1850a5a5755c9d294707604d937c8/docs/experiments/2026-12-11-maxwell-integration/long-context/results.md).

### Gemma 4 12B text generation

Gemma 4 12B text GGUFs in Q8_0 and UD-Q8_K_XL use the single-sequence CUDA
`generate` command. Build with cuBLAS for batched prompt processing.

```bash
M40LLM_ENABLE_CUBLAS=1 cargo build --release --features cuda --locked
target/release/m40-llm generate gemma-4-12b-it-Q8_0.gguf \
  "Hello! Are you there?" --top-k 1 --max-tokens 32 --require-sm52
```

The context limit is 32,768 tokens, counting the formatted prompt and output
budget. Use `--max-context-tokens` to lower it. Sliding-window layers retain
1,024 tokens, while global layers use the full context. Use
`--prompt-format raw` for a preformatted text prompt. The Gemma 4 path uses
exact attention by default and accepts `--kv-compress-mode off`.

See [M40 validation for the two Gemma 4 checkpoints](docs/gemma4_validation.md).

## Experimental Features

These areas are active research and should be treated as opt-in:

- Compressed KV-cache modes and long-context quality harness:
  [`docs/kv_compression.md`](docs/kv_compression.md)
- Runtime diagnostics, profiling flags, and graph debug knobs:
  [`docs/diagnostics.md`](docs/diagnostics.md)
- M40 performance roadmap, batching, CUDA Graphs, and backend direction:
  [`docs/roadmap.md`](docs/roadmap.md)
- Current benchmark history:
  [`docs/perf_baselines.md`](docs/perf_baselines.md)

## Useful Docs

- CUDA device selection and M40 guardrails:
  [`docs/device_selection.md`](docs/device_selection.md)
- CUDA parity grid and KV layout:
  [`docs/cuda_parity_and_kv_layout.md`](docs/cuda_parity_and_kv_layout.md)
- Minimal forward path notes:
  [`docs/minimal_forward.md`](docs/minimal_forward.md)

## Citations

Variable-length batching work is inspired by:

```bibtex
@inproceedings{zhang2025efficientgemm,
  title        = {An Efficient GEMM Acceleration Method for LLM Inference with Variable-Length Sequences},
  author       = {Zhang, Yu and Lu, Lu},
  booktitle    = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC25), Research Posters},
  year         = {2025},
  organization = {ACM/IEEE},
  url          = {https://sc25.supercomputing.org/proceedings/posters/poster_files/post167s2-file2.pdf},
  note         = {Research poster}
}
```

Compressed KV-cache experiments are inspired by:

```bibtex
@misc{deepseekai2026deepseekv4,
  title={DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence},
  author={DeepSeek-AI},
  year={2026},
}
```

The implementation does not attempt to reproduce either work exactly; both are
used as design inspiration for M40-specific experiments.

### Maxwell integration

- **Dense prefill fairness.** Agrawal et al. describe chunked prefill in
  Sarathi-Serve. Enriqxxx's proposal to cap prefill while clients are decoding
  inspired M40-LLM's opt-in dense buffered scheduler.
  [Sarathi-Serve (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/agrawal),
  [llama.cpp #30992](https://github.com/ggml-org/llama.cpp/pull/30992).
- **Joint Q8_0 FFN.** Shazeer defines SwiGLU. Anujj's fused gate/up and GLU
  work for dense and MoE matmuls in llama.cpp was an engineering precedent
  for studying fusion in M40-LLM's single-row path.
  [GLU Variants Improve Transformer (2020)](https://arxiv.org/abs/2002.05202v1),
  [llama.cpp #29948](https://github.com/ggml-org/llama.cpp/pull/29948),
  [llama.cpp #31188](https://github.com/ggml-org/llama.cpp/pull/31188).
- **Dense long-context attention.** Ainslie et al. describe the grouped-query
  attention architecture used by the opt-in head128 path.
  [GQA (EMNLP 2023)](https://aclanthology.org/2023.emnlp-main.298/).
- **Native Q8_0 loading.** The GGUF specification defines the file layout.
  The ggml block definition specifies the Q8_0 weight representation.
  [GGUF specification](https://github.com/ggml-org/ggml/blob/cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a/docs/gguf.md),
  [ggml Q8_0 block definition](https://github.com/ggml-org/llama.cpp/blob/775593b4b5dd531f7c80b028a4197d08a851a9a7/ggml/src/ggml-common.h).
- **CUDA Graph parity.** A proposal by theIvanR for legacy cuBLAS and graph
  compatibility prompted testing on older GPUs. The parity repair came from
  M40-LLM's own graph dispatch study.
  [llama.cpp #30727](https://github.com/ggml-org/llama.cpp/pull/30727),
  [M40-LLM graph qualification](docs/experiments/2026-12-11-maxwell-integration/foundation/results.md#graph-arithmetic).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Use Conventional Commits with a
descriptive body, and keep changes focused.
