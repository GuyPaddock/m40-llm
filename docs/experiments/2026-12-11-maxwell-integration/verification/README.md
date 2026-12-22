# Phase F · Four-row target verification on Maxwell

## Frozen question

On the [qualified joint-only runtime](https://github.com/GuyPaddock/m40-llm/tree/097792435090291038d47c31b7f64dac12ca15d2),
does sharing each prepared down weight across four candidate rows
reduce complete begin-through-commit latency by at least 5% against
both correct controls? November cleared that gate by a narrow margin
on a different arithmetic and dispatch path. Reproduce the comparison
on the current baseline. No tuning sweep or generation default change.

Use [the November study](https://github.com/GuyPaddock/m40-llm/tree/837e0708edda8ca4d74aabcf6436e18dfffad6bc/docs/experiments/2026-11-21-small-n)
and the [rollback fixtures](https://github.com/GuyPaddock/m40-llm/tree/081cc65d2d21834813bc2c4ccccdc3fe92dd2a64/tests/exact_verification.rs).
Keep ordinary QKV, bias, attention output and native vocabulary.
Neither the failed packed attention experiment nor the unqualified
vocabulary copy is necessary to expose four normalized rows to down.
Keep each full 32-product block on its native lane, the halving sum
tree and direct SiLU division. The old eight-product task order would
change cancellation and greedy ties. Retain the stream waits required
by the current producer and consumer streams.

## Correctness before timing

1. Adapt 0b7992b9da863473f2d13214bbb37ef6751a265e for explicit dense
   exclusive ownership. A borrowed attempt may commit only a verified
   prefix. Zero rejected KV, restore each layer length and never
   consume stale candidates on correction, cancellation or later reuse.
   Check invalid spans, aliases, foreign contexts, compressed storage,
   multi-sequence layouts, stop tokens and teardown. Refuse reuse after
   failed rollback. Exercise both builds.
2. Reuse the consecutive and near-tie controls from
   9d55c9abe2d28f1a48b01aa490e7ec4b712a9992 and
   fc487e89fd700f50135e885d9d38b3d8893f2a45. Start with an ordinary
   serial causal control and private scratch. For direct verification,
   adapt cac4c290afe8ac0482f36d7c6d6b339faf090eb4 and
   9aff60ad522ca4c1c14806b06479333b90cc345c. Require exactly four
   rows, Qwen2 Q8_0, 36 layers, D 2048, FFN 11008, head128 GQA 16/2,
   one dense cache and joint-only preparation on sm_52.
3. Match serial evaluation including greedy IDs, finite full logits
   and FP16 KV bytes. Force accepted prefixes 0 through 4, invalid
   commits, dropped attempts, ordinary correction and another batch.
   Keep near-tie fallback equivalent to the stable top-k one sampler.
   Use the 65-input historical short prompt, 512 outputs, seed zero
   and 1024 positions. Reuse the Phase E ordinary prefill order and
   its complete 512-row and 576-position reference. Check the initial
   row separately and every one of the remaining 511 row digests.
   Also compare the real task continuations with ordinary execution.
   Historical token predictions use different arithmetic and cannot
   substitute for this baseline.

## Operator and complete-target controls

Adapt 06765706fa6d9bbe4bcf122828bc689867ad24a7 for the same prepared
planes. At layers 0, 17 and 35 compare N = 1, 2, 3, 4, 8, 16,
independent prepared calls, the existing multirow split schedule
adapted to December arithmetic, native GGUF, available cached and
charged dequantization plus SGEMM, and shared rows in groups of four.
Prepared schedules must be bit exact. Report numerical differences
for alternate arithmetic separately and exclude it from exact timing
claims. Cover partial tiles, zero blocks, zero scales, poison guards and
tails. Record FP32 materialization, scratch, resource use, registers,
spills, wall and CUDA event spans. Never infer DRAM transactions from
source reuse. Use four columns and 256 threads for down. No extra
persistent weights in the candidate.

Retain the November operator headroom check using the current complete
target control. Stop promotion on a clear loss. Keep the explicit
three-schedule December correctness and transaction comparison for
an independent disposition even if an operator estimate looks poor.
Use 5a2966ba8131ff00c6b361dcb96d06b17883f17a and
b0afd1b40c3e22cd2351d66261385a235b1add20. All three schedules use
identical shared gate/up, hidden arithmetic and output sampling.
Time only after exact checks. Use one resident model and one release
binary. For each arm require 127 four-row transactions plus three
ordinary tails, identical outputs, valid lengths and expected launch
counts. Measure setup, prefill, targets, tails, teardown and whole
resident wall time separately. Include all 60 rejection and correction
observations over five rounds, three schedules and prefixes 0 to 3.

## Decision

Follow [the cumulative protocol](../README.md), including the common
M40 lock, preflight and continuous owner checks. Use Qwen model SHA-256
`4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d`.
Warm every arm, rotate and reverse order over five paired rounds, then
extend once to ten for relative MAD above 5%. Compare median per-request
mean transaction latency. Use 10,000 paired bootstrap resamples with
seed zero. Require a reduction of at least 5%, above twice the larger
relative MAD and with positive lower 95% bound against both controls.
Run twenty fresh rounds separately within one percentage point of the
gate or if an above-gate interval crosses zero. Stop on incorrect state,
invalid memory or unequal work. Missing controls and persistent noise
are inconclusive. Preserve negative evidence under integration-1211/f.
No live copy speculation unless the full verification gate passes.
The HTTP fairness study is independent.
