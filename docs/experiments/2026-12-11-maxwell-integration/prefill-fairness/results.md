# Dense buffered HTTP prefill fairness on the M40

**PASS for the opt-in 16-position scheduling policy.** All five
instrumented Qwen pairs cleared the 80% worst-gap target. The median
paired reduction was 98.898%, with a 95% interval of 98.894–98.899%.
The medium request's median time to first token rose 4.158%. Group
completion time with token tracing disabled rose 0.019%, within the
5% limit. Keep the policy off by default.

| Median across five pairs | Existing scheduler | 16-position policy |
| --- | ---: | ---: |
| Short maximum inter-token gap | 400.656 s | 4.415 s |
| Short median inter-token gap | 135.780 ms | 3,144.396 ms |
| Short P95 inter-token gap | 417.378 ms | 4,292.490 ms |
| Short tokens sampled during medium prefill | 0 | 123 |
| Medium time to first token | 400.649 s | 417.309 s |
| Mixed group completion, timing off | 433.940 s | 434.023 s |
| Aggregate throughput, timing off | 0.36871 tok/s | 0.36864 tok/s |
| Sampled process peak, all mixed arms | 7,848 MiB | 7,848 MiB |

The frozen makespan ratio compares the medians of the two arms.
All paired timing-off differences were within 0.25 seconds. The policy
spreads the original stall over many decode steps and increases
ordinary token gaps and medium TTFT. Its benefit applies to this
overlapping workload with dense KV and four buffered scheduler slots.

## Validation and recorded dispatch

The pinned Qwen2.5-3B Q8_0 model ran on both arms with 66 and 2,061
input positions and budgets of 128 and 32. All five staggered groups
overlapped in both arms. All 800 generated IDs per instrumented arm,
decoded text and both length stops matched. The ten timing-off trials
preserved text, input and output counts and stops against their
instrumented companions. All one-, two- and four-client controls
matched across arms.

Each instrumented candidate processed 123 or 124 mixed-tick chunks of
exactly 16 positions. The remaining prompt resumed once no decode was
ready. The baseline recorded zero chunks. The model and KV flags and
capacity stayed fixed. There were 38,759 samples attributed to 23
serial server processes. The higher 7,850 MiB peak in the short
concurrency controls occurred in both arms.

The four [lifecycle tests](check-chunking.sh) passed in each cuBLAS
mode. They cover one-token, exact and uneven chunks, multiple ready
decodes, arrivals, cancellation, slot reuse and fallback after the last
ready decode leaves. The actual Qwen test compares valid FP16 K/V in
all 36 layers after resuming the prompt and evaluating the first
continuation.
The short head64 and head128 [baseline controls](baseline.md) establish
the original stall. The independent packed softmax correctness repair
is present in both timed arms.

## Scope and provenance

`M40LLM_RESEARCH_DENSE_PREFILL_CHUNKS=1` affects mixed buffered
scheduler ticks with dense KV. Streaming and compressed KV continue
through their existing routes. Keep the head128 sequential fallback
and existing batch admission. This experiment qualifies scheduling
fairness for the measured pattern and checkpoint.

The measured runtime is `ce4aa13187a5f3cdec03aac9366df0c7be888775`.
The verified server SHA-256 is
`655158ab1245947ed6a9d6a42901be69383709baa2898469c46b52d24667ed52`.
The archive carries the CUDA 12.9.86 `sm_52` build records, driver
580.196.07, the M40 identity, prompt IDs, settings, traces and host
load. The warm alternating runs span 01:48–04:31 EST on December 20.
The user's VM remained active.

The October 23 research brief highlighted enriqxxx's
`--prefill-budget-busy` proposal to cap prompt work while another
client is decoding. It was the upstream engineering precedent for
this fairness experiment. Sarathi-Serve
provides the academic background for chunked prefill. [llama.cpp #30992](https://github.com/ggml-org/llama.cpp/pull/30992),
[proposal revision](https://github.com/ggml-org/llama.cpp/commit/77f9d4dfb4dc130c5b1f28edd567ce3db6b67e4f),
[Agrawal et al., Sarathi-Serve (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/agrawal).

The implementation carried into Phase H comes from M40-LLM's own
16-position scheduler and lifecycle tests. Its scope is mixed buffered
ticks with dense KV. [November scheduler](https://github.com/GuyPaddock/m40-llm/commit/092dcc4b5cccdb6afe5f525f26e9a0303dd8f7d0),
[December integration](https://github.com/GuyPaddock/m40-llm/commit/4958e8ca1f766ce87084a87bb85198702c287182).

See the [frozen protocol](README.md), [reproduction commands](replay.md),
[raw evidence](fairness-evidence.tar.gz) and
[checksum](fairness-evidence.sha256). The November scorer and the
independent replay both returned `PASS` from the recorded inputs.
