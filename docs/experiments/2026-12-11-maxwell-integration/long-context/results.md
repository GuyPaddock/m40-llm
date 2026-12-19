# Dense head128 attention at the scalar fallback

The [protocol](README.md) separates a dispatch diagnostic, a same-input
operator comparison and whole requests. All measurements here use the
Tesla M40, sm_52, CUDA 12.9.86 and driver 580.196.07. Paths in this
report are relative to `integration-1211/c/`. The user's VM remained
running. See the host timelines for CPU, VM, I/O and build activity.

## Reproduction on the native Q8 baseline

**PASS for the hypothesis that the cliff persists.** Five warmed
alternating pairs per build on the unchanged runtime gave the
following median event spans in milliseconds. The two columns
deliberately differ by one position.

| cuBLAS | 8,192 | 8,193 | MAD/median at 8,193 | Process peak MiB |
| --- | ---: | ---: | ---: | ---: |
| On | 17.709 | 9,580.123 | 0.054% | 136 |
| Off | 17.738 | 9,603.126 | 0.038% | 128 |

The historical 7.921 ms short event is not the control here. The
current main-based branch uses a different head128 implementation.
Each 8,192-position call uses the existing block reduction with
33,280 dynamic shared bytes. The next position selects the generic
kernel with one thread per query head and 130 evaluations of each
128-element dot. The switch exceeded the predeclared factor of ten
in both builds.

`baseline-01/1` at 6f316696c7fa750086b935ab91486d541c61ee67 completed
the first diagnostic. The subsequent shell audit expected server PID
files and failed on an unmatched glob. Replaying the original CLI
window with `bash -O nullglob` attributed all 234 samples to one PID
in `owners-recovered.tsv`. Preserve the empty first report. The
harness correction 10bac0da695fe554ef5cd74d35439a57e2653c18 collected
only the outstanding build under `baseline-02/0`. Its 235 samples
also have one owner. No measurements were repeated for that repair.

## Correctness and cost of sharing scores

**PASS for the isolated kernel and dynamic dispatch** at
1788e72d806e97d602f7f34419997c583278e77b. In `reference-01/` each build
matched every ordinary FP32 output bit at 8,191, 8,192, 8,193, 8,197,
8,448 and 8,449 positions, 2,048 outputs per length. The largest
absolute difference against the FP64 calculation rounded to FP32
was 3.73e-8. This includes an ineligible length above the new limit.
The fixture uses physical slot two, poisoned output and a NaN cache
tail.

In `graph-01/` both builds passed 22 comparisons with capacity 8,449
and 30 with capacity 8,193. Graphs captured with the flag enabled
replayed against ordinary disabled dispatch. The checks cover
head128, head64 and width seven, zero and over-capacity lengths,
changes in both directions, cancellation, repeated replay, ownership
and cleanup. After replay each initialized K/V half matched its
original bits. All query, device-length and output guards passed.
The compile-time range checks complement these tests because two
writers producing identical bits could evade an output comparison.

The new kernel uses 16 blocks of 128 threads for this geometry,
32 registers per thread and 33,808 static shared bytes per block
according to cuobjdump in both builds. Stack and local bytes are
zero. The score array uses 33,792 bytes. No additional session,
model, global scratch or partial buffer is allocated. The paths
use the same 25,952,256-byte dense fixture in `paired-01/`. Peak
sampled process memory for the combined arms was 136 MiB and 128 MiB
with and without cuBLAS. These measurements cannot separate
sub-sampling peaks or measure achieved occupancy.

[October split attention](https://github.com/GuyPaddock/m40-llm/blob/a07d1ecb22af18bd3b18a58a96b26a787b3e95a1/docs/experiments/2026-10-24-head128-attention.md)
assigns 128 partial blocks and 16 merge blocks at split eight,
with 65 KiB of reusable global workspace for 16 query heads. It
sums four products per lane and reduces them by warp shuffles,
then rescales partition statistics during the merge. The existing
short kernel also changes scalar summation order. Neither qualifies
as a bitwise scalar oracle. This is an architectural comparison.
No same-input speed ranking against split attention is established.

## Same-length comparison

**PASS for the operator gate.** Five alternating warmed pairs per
build held the length at 8,193. Every output matched its own warmup
and both warmups matched each other. The November paired reader
resampled the pairs 10,000 times with seed zero.

| cuBLAS | Scalar event ms | Extended event ms | Median rate ratio | Paired 95% interval | Extended MAD/median |
| --- | ---: | ---: | ---: | ---: | ---: |
| On | 9,621.548 | 4.241 | 2,268.7 | 2,266.7–2,274.7 | 0.078% |
| Off | 9,621.980 | 4.242 | 2,268.1 | 2,262.9–2,275.1 | 0.219% |

Median synchronized wall times in the same order were 9,621.530
and 4.251 ms with cuBLAS, 9,621.963 and 4.253 ms without. Median
host enqueue intervals increased from 8.36 to 22.63 microseconds
and from 9.33 to 23.53 microseconds. They include host dispatch
and driver submission. Events bracket one call on the decode stream
and may include idle time. Neither quantity isolates GPU service
time. The ratio applies only to the single fallback call. All earlier
positions still pay the full short-path cost.

## Full model requests

The instrumented engine ran the historical Qwen2.5-3B Q8_0 inputs
at 91dc51c0778642f7cc5bcf43dc6df7c43839242c with cuBLAS enabled.
See `short-01/`, `medium-01/` and `long-01/`. Timing includes prompt
encoding, dense sequential prefill, generation and decoding. It excludes
model load, a separate warmup, final state hashing and model teardown.
Every request uses 36 layers, 151,936 output logits and the original
3,279,519,744 bytes of model weights. The inputs exclude the extra BOS
inserted by the ordinary CLI. Do not pool these with Phase B.

| Policy and input count | Outputs | Request s | First token s | Median gap ms | P95 gap ms | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off, 65 | 512 | 83.478 | 7.615 | 148.47 | 166.52 | 3,275 |
| On, 65 | 512 | 83.493 | 7.622 | 148.44 | 166.56 | 3,275 |
| Off, 2,060 | 128 | 437.303 | 400.424 | 290.18 | 294.62 | 3,320 |
| On, 2,060 | 128 | 437.291 | 400.448 | 290.17 | 294.59 | 3,320 |
| Off, 8,197 | 0 | >3,600 | Censored | — | — | 3,536 |
| On, 8,197 | 128 | 3,595.959 | 3,560.721 | 277.44 | 278.54 | 3,536 |

Each short and medium row reports the median of five trials and
the pooled within-request gaps using the middle observation and
nearest-rank P95. Both long rows represent single trials. Gaps measure
engine sampling intervals. Dense KV allocations at capacities 1,024,
2,304 and 8,448 were 37,748,736, 84,934,656 and 311,427,072 bytes.
Long load times were 5.90 and 5.95 seconds respectively. Peak host
RSS was 6,667,316 and 6,667,388 KiB.

**PASS for short and medium compatibility.** Each request matched
the first ordinary request for its input on sampled IDs, output bytes,
all requested logit bits and live KV hashes. The paired whole-request
rate changes were −0.018% (95% interval −0.065% to +0.093%) and
+0.003% (−0.028% to +0.059%). Neither workload enters the new path.

**PASS for one long completion.** Ordinary execution finished position
8,192 in 3,559.792 seconds. The next scalar forward ran past the
one-hour deadline. It drained at 3,906.328 seconds, while still
processing the prompt. This drain time is not a completed request.
The enabled run finished all 128 requested outputs with 4.04 seconds
to spare. The deadline applies to a warmed, resident model. Including
the measured cold load would exceed the limit. The ordinary control
and enabled trace agree at position 8,193 on greedy ID 49414, all
151,936 logits and every valid FP16 key and value. See both
`transition.json` records.

**INCONCLUSIVE for general performance.** The censored control prevents
a paired end-to-end rate estimate or confidence interval. The narrow
deadline margin also leaves repeatability unresolved. No percentage
gain, default change or long-context memory saving follows.

## Independent full-output audit

**PASS for exact parity on the frozen request.** The independent
scalar oracle at d3e99694eb9f97d92abaab703d3143435e57d260 used the
same engine, inputs and dense cache with the opt-in path disabled.
The original control remained censored. The separate correctness
test in `oracle-01/` produced all 128 tokens independently. Every ID
and the decoded bytes matched. SHA-256 matched on all 19,447,808
requested FP32 logits and on the live FP16 K/V bytes at all 8,324
processed positions across 36 layers. The final sampled ID is not
processed again. No nonfinite outputs or tracked allocation leaks
were observed.

| Compared data | SHA-256 |
| --- | --- |
| Output rows | `303b6b276c8aea49f2e95c992b41efca31676117952cc737698262d6cfefc8ad` |
| Valid KV | `f3dbbc7ac42b92216a2ae13a63d74ac83656d0f1440ad545e8b38ef65c1f0a67` |

## Disposition

Advance the exact kernel for **opt-in long-request completion only**,
subject to a second completion and full regression checks on the
cumulative branch. It passed the frozen transition, numerical,
resource, graph and 3,600-second feasibility checks. The scalar
fallback could not reach the first output within that same budget.
Keep the environment flag off by default. No routing changes, split
workspace or automatic cache policy are justified. The unchanged
prefix already used 3,559.38 seconds of the enabled trial. Reducing
that cost would require a new study with a separate exactness gate.
Do not promote general speed, repeatability or cold-start claims.

## Replay

The [archive](evidence.tar.gz) has 522 files. Run from the research
worktree root with the pinned November paired reader built as in
the [native baseline](../native/README.md). The audit replays GPU
ownership windows, reference and graph counts, throughput statistics,
deadlines, token sequences, saved state digests and artifact identity.
It does not regenerate the original model outputs. The SHA-256 values
bind the compared bytes at execution time. The archive does not
include the full weight file or raw KV and logit arrays.

```bash
report=docs/experiments/2026-12-11-maxwell-integration/long-context
(cd "$report" && sha256sum -c evidence.sha256)
out=$(mktemp -d)
tar -xzf "$report/evidence.tar.gz" -C "$out"
bash "$report/audit.sh" "$out" ../research-1121/consolidation
```

All 252,483 sampled process observations were attributable to their
respective test windows. This is sampled telemetry at 250 ms, with
per-run clocks, GPU UUID, model inputs, compiler, clean source revision
and binary digest in the run directories. It cannot rule out activity
between samples. The scalar oracle accounts for 198,379 observations.
