# Native Q8 results on the Tesla M40

Use the [protocol](README.md), [failure controls](negative-controls.md)
and [ledger](../ledger.md). The foundation comparison uses
3cdfd19b7c09a3d65f0f9d092221614806fe3a72 with runtime
155d1f9fa90d5f1c2f165889db53f39af3d97d83. The native build is
3595748693ef93d48492db7c43d72aa038021678, unchanged in runtime and
tests from 98d8031779a11092d7d41f815fb961bb3ea46ac1. Paths below refer
to the raw workspace directory `integration-1211/b/`.

## Correctness

**PASS for native execution on the specified checkpoint.** In `qwen2/`
both cuBLAS builds generated the single digit 4 followed by the stop
token, IDs 19 and 151645, in both cache modes. Each of eight calls
used 20 input IDs, executed all 36 layers and recorded 5,313 native
projection launches. This accounts for 21 positions times 252 layer
projections and a tied output projection. Each sampled row contained
151,936 finite logits. Greedy tokens maximized the corresponding rows.
Repeated IDs and FP32 logit bits matched within each mode and build.
These checks passed again in all four full suites. No accuracy claim
beyond this input follows.

The model's weight payload was 3,279,519,744 bytes. No extra prepared
weights were requested. The 2,048-position canary reported 75,497,472
dense KV bytes and 89,068,176 compressed bytes, even though every
position fit in the recent window. The tracked count with the model
and workspace live was 3,279,727,624 bytes and returned to its starting
value on teardown. The counter excludes separately managed KV and
driver memory. Sampled process usage reached 3,325 MiB in `qwen2/`.
The [failed first attempt](negative-controls.md#failed-first-qwen-run)
is retained, including the arithmetic checks that passed before the
teardown assertion failed.

**PASS for explicit input cohorts.** Preformatted raw prompts had
66, 2,061 and 8,198 IDs. Each starts with BOS 151643, followed by every
ID from the corresponding 65, 2,060 and 8,197 historical request.
Explicit encoding with BOS suppressed reproduced the historical lists.
The existing prompt preparation behavior is unchanged.

The CUDA fixtures in `native1/`, `layer2/`, `embeddings1/`, `heads1/`
and `weight1/` cover native launch selection, matrix identity, negative
alias and extent checks, two-byte alignment, padded raw tiles, zero
scales and activations, device readback, signed Q8 blocks, dedicated
head priority and context clone lifetime. Both synchronous and
asynchronous projection paths matched their exact dyadic reference
with guard bytes intact. Standalone tests exercise the primitives.
They provide no independent throughput conclusion.

## Regression and evidence audit

| Build | Cargo-reported passes | Executed after excluding the optional unconfigured retrieval case | Graph replays |
| --- | ---: | ---: | ---: |
| Host | 134 | 134 | Inapplicable |
| CUDA/server with cuBLAS | 220 | 219 | 8 |
| CUDA/server without cuBLAS | 210 | 209 | 0 |
| CUDA with cuBLAS | 207 | 206 | 8 |
| CUDA without cuBLAS | 197 | 196 | 0 |

The build matrix in `combined/` passed formatting, strict all-target
Clippy and all four sm_52 release suites. Host-only server Clippy
also passed (`final-host-clippy.log`). Each CUDA suite reconciled
60 test executables with 60 completed invocations. All graph and
fallback comparisons matched. The 865 GPU process samples included
eight missing names and zero simultaneous owners. Sampling cannot
exclude short events between reads. The physical GPU lock was shared
across all tests and benchmark processes.

### Separate TinyLlama retrieval check

The 16-output control reproduced all eight answer misses from the
foundation. All eight 32-output diagnostics included the full code and
passed the harness's substring rule. They echoed the prompt and question
after the code. **FAIL for code-only instruction following** even at
32 outputs. **INCONCLUSIVE for compressed-history quality.** Both nominal
positions used the same short prompt and no historical blocks. The new
evidence isolates truncation as the cause of the earlier substring
misses. Retain both sets of results separately in `retrieval-16/` and
`retrieval-32/`. These checks ran under the same lock between the end
of the matrix and the start of serving regressions.

## Serving regressions

**PASS for the Gemma 4 controls.** In `regression-01/gemma/` the
foundation with cuBLAS and both native builds produced “Hello! Yes, I
am here.” on the 19-token prompt for both 12B Q8_0 and UD-Q8_K_XL.
Each of the six runs also rejected a 32,767-token prompt with a
two-token output budget at the 32,768-token limit. The short runs
allocated 27 positions each. These checks establish short generation
and input rejection only.

**PASS for default-cache TinyLlama output compatibility.** The December
11 release builds used cuBLAS and the same 46 input IDs, 128 greedy
outputs and length stop. CLI and buffered trace IDs matched. Timed
requests use the companion counts. The buffered measurements in
`regression-01/tiny-default/replay.json` cover five alternating pairs.

| Metric | Foundation | Native Q8 branch |
| --- | ---: | ---: |
| Median buffered wall time (s) | 5.2251 | 5.2095 |
| Median buffered throughput (outputs/s) | 24.4973 | 24.5703 |
| Throughput MAD / median | 0.0159% | 0.0529% |
| Median server CPU time (s) | 5.22 | 5.21 |
| Median launch to health (s) | 6.2490 | 6.2493 |
| Maximum sampled process memory (MiB) | 6,208 | 6,208 |

**FAIL for a performance or memory gain on this F16 control.** The
throughput difference was +0.298% with a paired 95% interval of
−0.036% to +0.440%. The observed peaks were identical. These numbers
describe compatibility on TinyLlama and say nothing about Qwen speed.

The ten measured server logs all select top-8 with direct FP16-K/Q4-V.
The reported 54,791,000 cache bytes are 8,653,656 above the dense
equivalent of 46,137,344. The components are 23,068,672 bytes each
for recent FP16 and old FP16 keys, 5,767,168 for Q4 values, 720,896
for scales and 2,165,592 for the summary index. These are cache bytes
within each process. Do not add them to the measured process peak.

The completed default cohort has 1,493 process samples covering 26
distinct PIDs, with no duplicate timestamp, and 1,941 device samples.
Device memory peaked at 6,212 MiB. Temperatures ranged from 45 to 63 °C.
The SM clock read 1,113 MHz in 1,814 samples. All 97 host snapshots
include the same QEMU PID. Its CPU tick count advanced by 343,988 at
100 ticks per second over 485.78 seconds, about 7.08 logical CPUs
on average. The largest ten-second CPU and I/O pressure readings
(`some`) were 2.29% and 0.51%. No sampled host record flagged a
compiler or package build. The host was shared, and a clean-host run
would be a separate population.

Use `regression-01/tiny-default/{processes.csv,gpu.csv,host-load.log}`
for those observations. The GPU monitor sampled every 250 ms and
the host monitor about every five seconds. Short overlaps or peaks
can fall between samples. For per-invocation attribution the reader
introduced at 6d8f55204a6f84073a2799d9a77ec91ed33c6032 uses each
server launch PID and the CLI windows in the original files.

### Interrupted dense run

**INCONCLUSIVE.** Keep `regression-01/tiny-dense/` as an interrupted
attempt. Its `timings.jsonl` ends at `pair-3-1` with three complete
pairs and one unpaired measurement. The following `pair-3-0.json` is
empty. The stop occurred during buffered measurement after warmup.
Exclude the entire attempt from estimates. Any later dense comparison
must use a fresh directory, warmups and complete alternating pairs.
The downstream Qwen short benchmark in `qualification.sh` never started
in this attempt. The canary above cannot substitute for that baseline.

The December 17 checkpoint manifest `b/checkpoints/2026-12-17.sha256`
records 869 files under the raw workspace, including the empty response
and the four release executables. Its SHA-256 is
`ea472cb67e699c77718fe028f140714d5abb09aea5c114879fca7e3976632ab7`.
The public evidence archive omits binaries. Use the manifest from the
raw directory to identify the original builds.

### Fresh dense comparison

**PASS for dense TinyLlama compatibility.** On December 17 the same two
executables ran a new five-pair screen in `regression-02/tiny-dense/`.
The driver was 580.196.07 on GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852.
After monitoring started, the card settled at 0% utilization with zero
MiB used and no compute owner. The build hashes match the December 11
preflight. The checkout at a15884ab8845b5da7e69a5562f983d34e2c5b5bc
differs from the build in documentation and evidence scripts only.
Both arms used 46 input IDs and the same 128 greedy IDs. All streaming
and buffered outputs matched the corresponding CLI trace.

| Metric | Foundation | Native Q8 branch |
| --- | ---: | ---: |
| Median buffered wall time (s) | 4.9320 | 4.9311 |
| Median buffered throughput (outputs/s) | 25.9528 | 25.9575 |
| Throughput MAD / median | 0.0311% | 0.0634% |
| Median server CPU time (s) | 4.93 | 4.94 |
| Median launch to health (s) | 5.9813 | 5.9815 |
| Maximum sampled process memory (MiB) | 6,200 | 6,200 |

**FAIL for a speed or memory gain.** Buffered throughput changed by
+0.018% with a paired 95% interval of −0.165% to +0.321%. Peak process
memory matched. The two cache modes ran on different dates with
different background activity. Compare arms only within each mode.

The reader attributed 1,439 dense process samples to 14 server PIDs
and 12 CLI windows. No sampled timestamp had two owners. The separate
1,878 device samples ranged from 30 to 58 °C and peaked at 6,204 MiB.
The SM clock was 1,113 MHz in 1,697 samples. The VM ran in all 94 host
snapshots, averaging 2.56 logical CPUs. No compiler or package builds
appeared in those snapshots. CPU and I/O pressure peaked at 7.05% and
14.36% during diagnostics, then 1.70% and 0.24% from the first timed
CLI invocation onward. Keep the initial 24.75 s CLI diagnostic separate
from the 11.21 s control median. The recorded times do not isolate a
single cause for the slow first invocation.

### Companion measurements

These five-pair medians use `tiny-default-companions.json` and
`tiny-dense-companions.json`. The CLI includes process startup. The
streaming client reports arrival times for 128 response records in
each request. The gap statistics pool the within-request gaps for
one arm. They include delivery and buffering. The uninstrumented
server supplies no per-token GPU or model timestamps.

| Cache and arm | CLI (s) | Stream (s) | First record (ms) | Median gap (ms) | P95 gap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default foundation | 11.95 | 5.2249 | 1,394.61 | 31.32 | 34.68 |
| Default native | 11.89 | 5.2271 | 1,391.33 | 31.41 | 34.64 |
| Dense foundation | 11.21 | 4.9421 | 1,333.04 | 29.61 | 32.36 |
| Dense native | 11.12 | 4.9462 | 1,333.98 | 29.74 | 32.42 |

All four companion throughput intervals include zero. Default CLI
changed by +0.505% [−1.158%, +3.056%] and streaming by −0.043%
[−0.291%, +0.590%]. Dense CLI changed by +0.809% [−1.349%, +0.900%]
and streaming by −0.084% [−1.054%, +0.116%]. The companion comparisons
support keeping the current F16 behavior.

## Qwen2.5-3B native baseline

**PASS for model admission and short serving regression.** In
`short-01/` both cache modes used the same Qwen file, 32,768 positions,
the complete raw prompt including BOS, seed zero and greedy top-k one.
The 66 inputs led to 512 generated IDs and a length stop. The traced
CLI and buffered HTTP ID files agree within and across modes. SHA-256
of each pretty-printed ID array is
`dc80455deb953a9dc384d26bcd01511d7d5014a68357c908882fdf494f353711`.
The warmups, buffered trials and streaming terminal outputs matched the
CLI text byte for byte. SHA-256 of that text is
`6bf697a66e176437dfbf5443b324a94542a8e6226f3b468f54e3e4fc2bf84899`.
Timed requests use companion ID counts. Neither endpoint reports
per-token model times. The run used all 36 layers, release CUDA 12.9.86,
sm_52 and cuBLAS. The executable SHA-256 was
`39e66f1596d2a9476760cd3ee89b628b7e7a2042d09aa91e4258d4755fdfe0c5`.

| Buffered HTTP population | Default top-8 direct | Dense FP16 |
| --- | ---: | ---: |
| Five-pair median wall time (s) | 88.5658 | 84.6975 |
| Five-pair median outputs/s | 5.7810 | 6.0450 |
| Five-pair throughput MAD / median | 0.190% | 0.172% |
| Fresh 20-pair median wall time (s) | 87.9293 | 83.9749 |
| Fresh 20-pair median outputs/s | 5.8229 | 6.0971 |
| Fresh 20-pair throughput MAD / median | 0.505% | 0.551% |
| Fresh 20-pair median server CPU time (s) | 87.950 | 83.995 |
| Fresh 20-pair median launch to health (s) | 6.252 | 6.376 |
| Peak sampled process memory in both populations (MiB) | 4,110 | 4,391 |

**FAIL for a cache policy change.** The initial +4.567% dense
throughput difference [3.862%, 4.938%] triggered the independent
confirmation. That yielded +4.709% [4.367%, 5.065%], below the
5% point-estimate gate. The intervals use 10,000 paired bootstrap
resamples and seed zero. Both medians include prompt work. Each fresh
server ran a warmup before measurement. Readiness includes the
pre-launch snapshot and polling granularity. No comparison with Phase
4 or with an unsupported main Qwen path is implied.

Default KV allocated 912,010,896 bytes against a dense equivalent
of 1,207,959,552. The direct layout included 37,748,736 recent FP16
bytes, 603,979,776 old key bytes, 150,994,944 old value bytes,
9,437,184 scale bytes and 109,850,256 index bytes. Relative to dense,
default saved 281 MiB of sampled process peak (6.40%) and took 4.71%
longer by the confirmation wall medians. This fails both the 10% peak
saving and 3% slowdown limits. The request fits in the recent window.
The reserved backing comparison supplies no evidence about the quality
or speed of consuming selected historical blocks.

| Single companion per mode | Default | Dense |
| --- | ---: | ---: |
| Traced CLI wall (s) | 93.71 | 90.31 |
| CLI peak host RSS (KiB) | 6,677,292 | 6,677,240 |
| Warmed streaming wall (s) | 88.200 | 84.734 |
| First nonterminal arrival (ms) | 9,166.24 | 8,957.45 |
| Median arrival gap (ms) | 0.0111 | 0.0125 |
| P95 arrival gap (ms) | 1,321.62 | 1,288.43 |

Both streams delivered 512 nonterminal records. In each, 357 of 511
arrival gaps were under a millisecond and 47 exceeded a second. The
client timestamps received chunks and the server uses an eight-entry
channel. These observations cannot separate model generation, queuing
and transport. **INCONCLUSIVE** for model-level inter-token latency.
Retain the public streaming contract and measure dense buffered fairness
independently in Phase H.

The shared lock covered collection and teardown. The reader attributed
37,929 process samples to 54 server launches and two CLI windows.
The device monitor recorded 38,716 samples, 49–64 °C, 1,113 MHz on
37,972 samples and a 4,395 MiB maximum. The final snapshot recorded
zero MiB and no compute owner. QEMU appeared in all 1,917 host
snapshots, averaging about 9.82 logical CPUs. Maximum 10-second CPU
and I/O pressure during confirmation reached 20.75% and 3.44%.
No sampled host record flagged a build. Preserve this shared-host
qualification separately from future clean-host runs.

## Reproduction and scope

The [archive](evidence.tar.gz) has 2,222 files. Extract it under an
empty directory to recover the `b/` hierarchy. Use the [checksum](evidence.sha256)
and run the following offline replay from the integration checkout.
The November estimator must be built as in the [foundation protocol](../README.md).

```bash
d=docs/experiments/2026-12-11-maxwell-integration
bash "$d/native/replay.sh" ../research-1121/consolidation
```

The replay checks the retained checkpoint digests except binary files,
matrix counts and fixtures, the unchanged canary patch, separate
retrieval outcomes, Gemma outputs and context errors, sampled owners,
token traces, HTTP responses, paired statistics and confirmation.
It reconstructs both TinyLlama companion reports. Run
`bash "$d/native/archive.sh" "$RAW" "$d/native"` only on the original
workspace to package the full raw evidence. Keep earlier archives intact.

For fresh hardware collection follow the [native protocol](README.md).
The matrix and first serving attempt used 3595748. The optional
retrieval controls used the archived `b/retrieval-control.sh` and
`b/retrieval.sh` at that same build revision. The recorded continuation
`b/resume-02.sh` used a15884a, a completed default comparison and
unchanged matrix executables. It held the lock for the fresh dense run,
released it and acquired it separately in the Qwen runner. The original
`b/qualification.sh` and interrupted files remain for provenance.
Never append to an interrupted timing population.

Carry native Q8 model support into the long-context experiment. Keep
prepared projections, speculative verification and scheduling changes
outside this baseline. No native Q8 acceleration flag or new cache
default is introduced.
