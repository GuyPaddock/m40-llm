# Gemma 4 12B validation on Tesla M40

The tests used `aa66342` in release mode on a 24 GB Tesla M40, CUDA
12.9.86, and driver 580.196.07. The llama.cpp reference was build
`b9013-e48034dfc` with FP16 K and V. Both GGUFs came from the same
[Unsloth revision](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/tree/1544c4b112dd367f0ef6844ff28fbaea167b4de1).

| GGUF | SHA-256 | 32,768-token check | Sampled VRAM |
| --- | --- | --- | --- |
| `gemma-4-12b-it-Q8_0.gguf` | `acaed337ee49878a1037d6f5bb5ddaa2d18fa7e75b3e5d307cdefd7d405c4a40` | Passed in 31 min 44 s | 15,325 MiB |
| `gemma-4-12b-it-UD-Q8_K_XL.gguf` | `612de114da757231e1bc9383722b971be97aa29eb1c4c35ef836d6b3c7ed5ad0` | Passed in 32 min 02 s | 16,247 MiB |

Each serial boundary run processed 32,767 prompt tokens and generated one
token. The elapsed times include loading. The VRAM values are per-process
samples taken during prefill.

Both models produced the same 19 prompt IDs and greedy text as llama.cpp for
`Hello! Are you there?` with an eight-token output budget. With a 1,055-token
prompt that crossed the sliding window, both models answered `Blue` and
stopped, matching llama.cpp. A request with a 32,767-token prompt and
two-token output budget returned the context-limit error before weight
upload. The CUDA sliding-window test matched a CPU logits reference across
a ring wrap with a subsequent global-attention layer.

The mixed checkpoint matched the short reference with cuBLAS compiled out.
Llama 3.2 1B F16 and Qwen2.5 3B F16 also generated text with cuBLAS
enabled, dense KV, and a 256-token context.

Build and run the boundary check with cuBLAS enabled. Substitute the second
GGUF filename for the mixed-format check.

```bash
source scripts/dev-env.sh
M40LLM_ENABLE_CUBLAS=1 cargo build --release --locked --features cuda --bin m40-llm
prompt=$(perl -e 'print " a" x 32766')
target/release/m40-llm generate gemma-4-12b-it-Q8_0.gguf "$prompt" \
  --prompt-format raw --max-tokens 1 --top-k 1 --require-sm52
```
