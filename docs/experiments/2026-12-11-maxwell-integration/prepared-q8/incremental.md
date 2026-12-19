# Incremental qualification

The initial protocol requires a direct comparison against a cheaper
passing subset before admitting a combined winner. This addendum
identifies the applicable controls after the independent down
and token arms passed. Freeze before collecting these pairs.

Use the identical serving binary, release arguments, default-cache
HTTP requests, exact input and output checks, warmups, paired reader
and stopping rules in [the original protocol](README.md). The
historical reader additionally triggers a separate confirmation
within one percentage point of its older 3% criterion. Retain that
confirmation whenever requested. The promotion threshold stays 5%.

1. Compare both prepared families with down alone. A failure
   excludes vocabulary preparation as an addition to down for
   ordinary sampling, regardless of the large comparison against
   native.
2. Combine the two independently passing switches with
   `M40LLM_Q8_EXECUTION_FAMILIES=down`, 823 MiB and
   `M40LLM_CUDA_GREEDY_ARGMAX=1`. First run the normal 66/512
   serving companion and require the 20,772 split launches, 511
   readback attempts and all native IDs. Compare down plus token
   against down alone and against the memory-neutral token arm.
   Both comparisons must pass to recommend combining them.
3. If adding token readback to both prepared families passes,
   compare that arm directly against down plus token. Admit the
   vocabulary addition in this combination only if it passes the
   same gate. If down plus token failed, the three-way nominee must
   also beat the best passing smaller combination. No untested
   combination becomes an integration recommendation.

Do not change kernels, launch settings or workload. No additional
layout search follows these direct subset checks. Keep a passing
option independent of its combinations. In particular, a failure
of the incremental vocabulary arm does not change native Q8 output
head support or the eligibility of device token readback.
