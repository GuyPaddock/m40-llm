# Dense startup diagnostic

The original five-pair serving screen showed median launch-to-health
times of 6.508 s on main and 6.786 s on the foundation with 250 ms
polling. Four pairs put integration second in readiness. Default-cache
medians were 6.504 and 6.503 s. A one-poll difference can obscure a
small regression. Keep this check separate from the serving screen.

Keep the same release binaries, TinyLlama F16, dense policy and idle
server workload. Use a fresh process for each arm. After one warmup
per arm, record five alternating pairs from just before process launch
through the first successful health probe with a 25 ms sleep between
attempts. Require all launches healthy and exclusive M40 use. Check
the median and paired differences against the observed scatter.
A repeated slowdown beyond two times the larger MAD/median with a
positive lower 95% bound calls for investigation before advancing.
This diagnostic can flag a regression. It cannot qualify a performance
promotion. Run from the repository root with the foundation environment
and a new directory via `bash "$h/health.sh" "$RAW/a/health-01"`.
