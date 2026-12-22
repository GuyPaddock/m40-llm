# Phase C cumulative result

**PASS for exact opt-in long-request completion.** Leave
`M40LLM_LONG_CONTEXT_ATTENTION` off by default. Only the value `1`
selects the bounded kernel, only for single-sequence dense GQA with
128 components per head at 8,193 through 8,448 positions. Graphs
retain the policy at capture. See [runtime details](../../../minimal_forward.md#dense-head128-attention)
and the [source report](https://github.com/GuyPaddock/m40-llm/blob/ea2713f3a9f1850a5a5755c9d294707604d937c8/docs/experiments/2026-12-11-maxwell-integration/long-context/results.md).

**INCONCLUSIVE for a general speed improvement.** The ordinary
baseline produced zero outputs before the one-hour deadline.
The later scalar oracle was for correctness only. Neither the
isolated 8,193-position operator ratio nor the untimed reference
is evidence of a paired whole-request speedup. Retain the existing
cache policy and context limit.

Grouped-query attention is the model architecture for this comparison.
Phase C ports M40-LLM's bounded dense head128 implementation.
[Ainslie et al., GQA (EMNLP 2023)](https://aclanthology.org/2023.emnlp-main.298/),
[M40-LLM kernel and regressions](https://github.com/GuyPaddock/m40-llm/commit/72a0b9939af7300a9a4a4d40e470dc84b10474eb).

## Full-output comparison

On the Tesla M40, the cumulative port at
b71ab2de7ec793354904edda8d6619a79791dbee completed 128 outputs from
the 8,197 historical Qwen IDs in **3,598.560 seconds**, leaving 1.44
seconds of margin. The source trial completed in 3,595.959 seconds.
These are separate resident-model feasibility runs. The port's first
token took 3,563.255 seconds and its sampled process peak was 3,536
MiB. Loading alone took an additional 6.015 seconds. Do not rely on
an hour-long cold-start or serving deadline. The historical no-BOS
input differs from the 8,198 IDs of an ordinary raw request.

All greedy IDs, decoded bytes, all 128 FP32 logit rows and valid FP16
K/V across 8,324 positions and 36 layers matched the independent
scalar reference. The first extended position matched separately.
Both cuBLAS settings passed the six-length FP64 and exact fixtures
and 52 dynamic graph comparisons per build, including cancellation,
capacity, nonzero slots and above-limit fallback. There is no new
persistent GPU allocation. No model-quality extension follows from
this single checkpoint.

## Compatibility with the flag off

The [qualification protocol](README.md) used the same runtime at
8cd79fd6b2ca3be308963f97b687e94f2f4541fd. Formatting and strict
Clippy passed for host, CUDA and CUDA/server. All four release
artifacts contain sm_52 code from CUDA 12.9.86. The host suite
passed 134 checks. CUDA/server executed 222 and 212, CUDA alone
209 and 199, in cuBLAS on/off order. Each count excludes one
unconfigured retrieval test reported as successful by the framework.
The process monitor recorded 3,201 samples, including 18 without
a process name. The audit found no concurrent samples.

The separate configured retrieval smoke reproduced Phase B. In each
build all four old/recent TinyLlama cases failed at 16 generated
tokens, including dense, and all four passed with the 32-token
diagnostic. Preserve both caps. Short answers were truncated and
cannot qualify compressed-cache accuracy. Both Gemma 4 formats
passed the six generation checks and corresponding limit rejections
against the foundation control. The native canary and four runs
of the historical short request matched the recorded IDs or full
state checks as applicable.

## Serving against Phase B

Each row uses five alternating pairs with the Phase B binary at
3595748693ef93d48492db7c43d72aa038021678. Rates are generated tokens
per second over the complete warmed buffered HTTP request. The 95%
interval resamples pairs 10,000 times with seed zero. Peak memory is
the largest sampled process value across CLI and HTTP, equal across
builds within every row.

| Model and policy | B | C | Change | 95% interval | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyLlama default | 24.615 | 24.627 | +0.049% | −0.091 to +0.183% | 6,208 |
| TinyLlama dense | 25.934 | 25.902 | −0.123% | −0.461 to −0.012% | 6,200 |
| TinyLlama dense repeat | 25.883 | 25.833 | −0.192% | −4.814 to +0.213% | 6,200 |
| Qwen default | 5.842 | 5.840 | −0.027% | −0.063 to +0.189% | 4,110 |
| Qwen dense | 6.099 | 6.109 | +0.160% | +0.032 to +0.468% | 4,391 |

CLI and buffered signatures matched within and between builds.
Streaming companions matched the decoded outputs. Each TinyLlama
request used 46 prompt IDs and 128 outputs. Each Qwen request used
66 and 512, including the raw BOS. All 23,984 serving process samples
were attributed to test windows. Sampling can miss transient peaks.

TinyLlama dense warranted a repeat because the original interval
excluded zero. The head64 SASS dumps matched byte for byte. Both
point estimates were smaller than twice the larger MAD/median. The
independent repeat included a 5.192-second final candidate request
when the host CPU pressure average over ten seconds reached 7.38%.
The GPU clock remained at 1,113 MHz. Keep that observation and both
populations. Host load is a possible contributor. A small slowdown
remains possible and the repeat did not establish a material regression.

## Evidence

The [cumulative archive](evidence.tar.gz) contains 1,907 files from
`integration-1211/c/`. It includes the recorded build configuration,
input and executable checksums, output signatures, logs, timings and
the retrieval and dense follow-up scripts. The separate research
archive contains the original 522 files, including the scalar oracle.
Use [replay.sh](replay.sh) with the November checkout to verify the
cumulative artifact without a GPU.

```bash
bash docs/experiments/2026-12-11-maxwell-integration/long-context/replay.sh ../research-1121/consolidation
```
