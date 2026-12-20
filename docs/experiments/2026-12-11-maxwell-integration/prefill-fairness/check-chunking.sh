#!/usr/bin/env bash
# Run the scheduler lifecycle suite with each checked sm_52 executable.
set -euo pipefail
build=$(realpath "${1:?matched candidate build directory}")
out=$(realpath -m "${2:?new lifecycle evidence directory}")
study=docs/experiments/2026-12-11-maxwell-integration
source "$study/foundation/device.sh"
source "$study/foundation/server.sh"
mkdir "$out"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(<"$build/revision")"
(cd "$build" && sha256sum -c SHA256SUMS)
clear_flags
export M40LLM_FORCE_M40=1 M40LLM_SERVER_BATCH_DECODE=1 M40LLM_SERVER_BATCH_PREFILL=1
digest=4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d
export M40LLM_Q8_GENERATION_MODEL="$HOME/.ollama/models/blobs/sha256-$digest"
export M40LLM_Q8_PROMPT_MANIFEST="$manifest"
printf '%s  %s\n' "$digest" "$M40LLM_Q8_GENERATION_MODEL" \
    a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1 "$manifest" > "$out/input.sha256"
sha256sum -c "$out/input.sha256"
trap stop_study EXIT
nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu --format=csv --loop-ms=100 > "$out/gpu.csv" &
monitor_pids+=("$!")
nvidia-smi -i "$gpu" --query-compute-apps=timestamp,pid,used_gpu_memory --format=csv --loop-ms=100 > "$out/processes.csv" &
monitor_pids+=("$!")
filter=server::prefill_chunk_tests::
for b in 1 0; do
    export M40LLM_ENABLE_CUBLAS=$b
    exe="$build/server-tests-$b"
    test "$("$exe" --list | rg -c "^$filter")" = 4
    {
        meta
        sha256sum "$exe" src/server.rs src/server/prefill_chunk_tests.rs
        cuobjdump -lelf "$exe" | rg sm_52
        "$exe" "$filter" --include-ignored --nocapture --test-threads=1 &
        pid=$!
        echo "$pid" > "$out/$b.pid"
        wait "$pid"
        snap
    } > "$out/$b.log" 2>&1
    rg 'test result: ok. 4 passed; 0 failed; 0 ignored' "$out/$b.log" > "$out/cublas-$b.pass"
    # Tie each suite receipt to the verified executable and run output.
    {
        git rev-parse HEAD
        sha256sum "$exe" "$out/$b.log"
        cat "$out/cublas-$b.pass"
    } > "$build/cublas-$b.pass"
done
stop_study
monitor_pids=()
snap > "$out/after"
# Fast tests may complete between samples. Mark those misses in the receipt,
# and refuse any owner other than the two launched test PIDs.
python3 - "$out" <<'PY'
import csv
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
allowed = {int((path / f"{mode}.pid").read_text()) for mode in (0, 1)}
samples = {}
with (path / "processes.csv").open() as stream:
    for sample in csv.DictReader(stream, skipinitialspace=True):
        pid = int(sample["pid"])
        assert pid in allowed, f"unexpected GPU process {pid}"
        samples[pid] = samples.get(pid, 0) + 1
(path / "owners.json").write_text(json.dumps({
    "launched_pids": sorted(allowed), "sample_counts": samples,
    "unsampled_pids": sorted(allowed - samples.keys()),
}, indent=2) + "\n")
PY
