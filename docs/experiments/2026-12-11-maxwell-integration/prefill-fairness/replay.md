# Fairness study execution and replay

Use the main-based worktree for builds and the common M40 lock for
HTTP measurements. Keep the model, all owner flags and the client
clock constant between arms. The runner hashes each model, prompt
manifest, server and client binary. It saves the actual prompt IDs
before starting the first server and records each server's flags,
command, PID, clock state and resident peak.

```sh
source scripts/dev-env.sh
export RAW="$(realpath ../integration-1211)"
study=docs/experiments/2026-12-11-maxwell-integration/prefill-fairness
bash "$study/build-fairness.sh" "$RAW/h/baseline-build"
```

The build records its input revision, staged patch and artifact
checksums. If the build used staged changes, commit them and verify
that the commit reproduces the saved patch exactly before writing its
revision to the build directory. An already committed source tree
has an empty patch.

```sh
build="$RAW/h/baseline-build"
git diff --binary "$(cat "$build/input-revision")" HEAD |
    cmp - "$build/sources.patch"
git rev-parse HEAD > "$build/revision"
bash "$study/http-fairness.sh" head64-baseline "$RAW/h/head64-baseline" "$build"
bash "$study/http-fairness.sh" head128-baseline "$RAW/h/head128-baseline" "$build"
```

The head64 reproduction uses the retained F16 TinyLlama model and
the first half of the medium prompt's words. The head128 reproduction
uses the full original Qwen prompt. Both sample the original short
request and exercise one, two and four simultaneous clients.

After the candidate passes the lifecycle suites in both CUDA builds,
run `http-fairness.sh compare` with the checked candidate build
directory. The script requires the two suite receipts. It alternates
baseline and candidate server processes with the same executable and
runs matched timing-off companions. The only policy difference
between arms is the 16-position flag. Its output contains both the
November scorer's decision and the independent replay.

```sh
python3 "$study/replay-fairness.py" --baseline "$RAW/h/head64-baseline"
python3 "$study/replay-fairness.py" --require-dispatch "$RAW/h/compare"
```

The baseline replay requires an overlapping gap during the medium
request's measured prefill. The comparison uses the frozen maximum
short-request gap across the entire trace. It also reports the median
and P95 gaps, medium first-sample time, group wall time, aggregate
throughput, short samples during medium prefill and sampled process
peak. Preserve the input manifests and raw responses for each arm.

Replay the published cohort from its archive without starting CUDA.
Use a fresh extraction directory and the recorded device-log timezone.

```sh
(cd "$study" && sha256sum -c fairness-evidence.sha256)
mkdir -p "$RAW/h/replay-archive"
tar -xzf "$study/fairness-evidence.tar.gz" -C "$RAW/h/replay-archive"
measured="$RAW/h/replay-archive/compare-01"
TZ=America/New_York bash -O nullglob "$study/../foundation/gpu-owners.sh" "$measured" |
    cmp - "$measured/owners.tsv"
python3 "$study/replay-fairness.py" --require-dispatch "$measured" |
    cmp - "$measured/replay.json"
```
