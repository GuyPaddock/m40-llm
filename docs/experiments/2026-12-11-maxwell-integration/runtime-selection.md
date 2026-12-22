# Qualified Maxwell runtime choices

The cumulative release enables checked GGUF loading, native Q8_0
projections and output heads, and the repair for synchronous host
uploads. These changes support the admitted Qwen2.5-3B checkpoint
without a second representation of its weights. Keep the existing
direct FP16-K/Q4-V cache consumer and its established defaults.
[Foundation](foundation/results.md), [native admission](native/results.md),
[upload exposure](prepared-q8/uploads.md)

Fresh dense and compressed allocations complete device initialization
before the first consumer. The existing packed prefill synchronizes
its shared softmax maximum before reusing the scratch slot.
[Cache initialization](prefill-fairness/kv-initialization.md),
[packed prefill parity](prefill-fairness/packed-parity.md)

## Optional controls

Use the measured workloads to choose which feature to qualify in
your deployment. The optional controls default to off. The small
Qwen measurements use one warmed buffered request, the default
compressed cache, 66 input IDs, 512 generated IDs and top-k one.

| Choice | Supported use and cost | Evidence |
| --- | --- | --- |
| CUDA Graphs | `M40LLM_DECODE_GRAPH=1` opts into the repaired capture and replay path. Graphs retain their capture-time policy. | Exact comparisons passed across ordinary and replay dispatch, including the 8192/8193 boundary. General speed remains unqualified. [Graph results](foundation/results.md) |
| Long dense head128 attention | `M40LLM_LONG_CONTEXT_ATTENTION=1` enables the bounded last-token operator for one dense FP16 sequence at 8,193–8,448 positions. Other lengths and layouts use their original dispatch. | The exact Qwen continuation completed within the resident deadline. The censored ordinary run leaves the general speed gain inconclusive. [Long-context results](long-context/results.md) |
| Guarded greedy readback | `M40LLM_CUDA_GREEDY_ARGMAX=1` selects the eligible ordinary Q8_0 top-k-one path. The full host sampler handles near ties and diagnostics. | +6.22% through the measured buffered request at 4,110 MiB peak in either arm. [Corrected results](prepared-q8/results.md) |
| Prepared down weights | Use `M40LLM_Q8_EXECUTION_WEIGHTS=split` and `M40LLM_Q8_EXECUTION_FAMILIES=down` for the checked Maxwell cache. Qwen needs at least 823 MiB of plane budget. The original GGUF stays resident. | +43.05% with down alone and +56.94% with guarded readback, each in its own native comparison. Peak grew from 4,110 to 4,933 MiB. [Corrected results](prepared-q8/results.md) |
| Joint-only gate/up FFN | With prepared down, set `M40LLM_Q8_FFN_KERNEL=joint-shared-scales-128`. Allow at least 2,468 MiB of total plane budget on the qualified 36-layer Qwen geometry. | +23.66% incremental throughput over the down and guarded-readback path at 4,933 → 6,580 MiB peak. [Joint FFN results](compound-q8/results.md) |
| Dense prefill fairness | `M40LLM_RESEARCH_DENSE_PREFILL_CHUNKS=1` lets one waiting prompt advance by at most 16 positions while buffered decodes have work. | In the mixed Qwen cohort the worst short-client gap fell 98.90%, while median gap rose to 3.144 s and medium TTFT rose 4.16%. [Fairness results](prefill-fairness/results.md) |

The startup budget in `M40LLM_Q8_EXECUTION_BUDGET_MB` covers
the additional planes. Reserve memory separately for the original
weights, KV, workspace and allocator overhead. The native per-row
weights remain the control for unselected projections, batched
execution and graph dispatch where the corresponding opt-in is
outside its supported scope. See [runtime conditions and errors](../../minimal_forward.md).

Use the direct, paired comparisons for performance estimates.
The independent down, token and joint cohorts have different
controls. Cold requests also incur the preparation and model-load
costs recorded in their reports. Recheck the actual context capacity
and memory peak on the intended endpoint before enabling a choice.

### Buffered scheduling

The fairness option uses the existing `M40LLM_SERVER_BATCH_DECODE=1`
scheduler with `--kv-compress-mode off`. The measured setup used
`M40LLM_SERVER_BATCH_DECODE_SLOTS=4` and
`M40LLM_SERVER_BATCH_PREFILL=1`. Whole-prefix packing retains its
original admission checks and excludes partial prompts. A partial
prompt can finish in one tick after the ready decode queue empties.
The existing head128 fallback remains available. Compressed KV and
streaming use their existing routes.

Leave `M40LLM_RESEARCH_GENERATION_METRICS` and
`M40LLM_RESEARCH_TOKEN_TIMINGS` unset for ordinary responses. Setting
the former to `1` adds counts and stop reason to buffered scheduler
responses. Setting the latter to `1` also records per-token clocks,
sampled IDs and executed chunk widths. Both settings are diagnostic.

## Excluded December candidates

- Prepared vocabulary copies stay on research. The early upload
  failure prevented attribution to kernel arithmetic. The corrected
  integration chose guarded readback with the native vocabulary
  weights. [Upload audit](prepared-q8/uploads.md)
- Redundant Q8 gate/up storage and packed attention stay on research.
  Joint-only removes the duplicate allocation. Packed attention lost
  25.08% throughput in its controlled comparison. [Joint experiment](compound-q8/results.md)

The selected decoder preserves the measured output and KV traces.
The retrieval controls recorded answer failures for TinyLlama at a
16-token budget in both dense and compressed modes, with passes at
32. Treat these as bounded task results. The exact execution checks
supply no evidence that changed outputs or approximations preserve
model quality. [Cumulative model checks](compound-q8/results.md)
