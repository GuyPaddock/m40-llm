# Dense scheduler baseline

Both mixed workloads reproduced a stall in the short request while the
medium prompt finished prefill. The unmodified scheduler ran from
9fc03d1a848027b2520961eba4eb421d5aa30420 with opt-in diagnostics,
NVCC sm_52 and cuBLAS. The actual overlap and process owners passed
the independent replay. Both workloads used four dense sequence
slots and the model's declared context capacity.

| Measure | TinyLlama F16 head64 | Qwen2.5-3B Q8_0 head128 |
| --- | ---: | ---: |
| HTTP short / medium inputs | 93 / 1,175 | 66 / 2,061 |
| Short median sample gap | 33.85 ms | 136.05 ms |
| Short P95 sample gap | 86.89 ms | 419.56 ms |
| Largest short gap during medium prefill | 60.532 s | 400.866 s |
| Medium time to first sample | 60.523 s | 400.841 s |
| Short samples during medium prefill | 0 | 0 |
| Mixed server process peak | 6,332 MiB | 7,848 MiB |

The Qwen one-, two- and four-client controls returned the same
128 generated IDs and stopped at the length budget. The main-based
scheduler used its existing head128 fallback. The Qwen request strings
remain from November, and the recorded ID counts include the additional
HTTP BOS used by this integration base.

The TinyLlama short request in the mixed workload matched the one-client
control. Some simultaneous two- and four-client responses differed at the
first token with packed prefill requested. Treat this as an observation
on the existing opt-in route. A separate first-token diagnostic compares
the pinned main executable and this baseline with packed prefill off and
on.

The raw directories are `integration-1211/h/head64-baseline-01` and
`integration-1211/h/head128-baseline-01`. Each preserves the prompt
bytes and IDs, trace clocks, server binary checksums, monitored
owners and `baseline.json` replay output.
