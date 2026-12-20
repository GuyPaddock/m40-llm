#!/usr/bin/env bash
# Run from the compound-Q8 worktree, after the correctness and operator gates.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
matrix="$RAW/e/serving-build"
prior="$RAW/d/cumulative/recheck/combined"
test "$(cat "$prior/revision")" = 18895a778036dd9fca3f45572866da8f9b216c6c
git diff --exit-code bace1b1c0da4f2c92a68702e194fa381449e8bd6 HEAD -- src cuda Cargo.lock Cargo.toml build.rs
test -z "$(git status --porcelain)"
case "${1:?build or named comparison}" in
    build)
        mkdir "$matrix"
        git rev-parse HEAD > "$matrix/revision"
        git status --porcelain > "$matrix/status"
        export M40LLM_ENABLE_NVCC=1 M40LLM_ENABLE_CUBLAS=1 RUSTFLAGS=-Dwarnings CARGO_TARGET_DIR=target/1
        {
            rustc --version
            nvcc --version
            echo "RUSTFLAGS=$RUSTFLAGS release --locked --features cuda,server sm_52 cuBLAS=1"
            cargo fmt --all -- --check
            cargo clippy --locked --features cuda,server --all-targets -- -D warnings
            cargo build --release --locked --features cuda,server --bin m40-llm
            cp "$CARGO_TARGET_DIR/release/m40-llm" "$matrix/cuda,server-1.bin"
            sha256sum "$matrix/cuda,server-1.bin" > "$matrix/cuda,server-1.sha256"
            cuobjdump -lelf "$matrix/cuda,server-1.bin" | grep sm_52
            cuobjdump --dump-resource-usage "$matrix/cuda,server-1.bin"
        } > "$matrix/build.log" 2>&1
        touch "$matrix/built"
        exit 0 ;;
    joint|packed) control=down; candidate=$1 ;;
    ownership) control=retained; candidate=joint ;;
    combined)
        for arm in joint packed; do
            jq -e '(.confirmation // .extended // .screen).gate.passes_november_speed_gate' \
                "$RAW/e/http-$arm/replay.json" >/dev/null
        done
        control=$(jq -sr 'map((.confirmation // .extended // .screen).arms[1].median_http_tokens_s)
            | if .[0]>=.[1] then "joint" else "packed" end' \
            "$RAW/e/http-joint/replay.json" "$RAW/e/http-packed/replay.json")
        candidate=combined ;;
    *) exit 2 ;;
esac
test -f "$matrix/built"
for arm in "$control" "$candidate"; do
    for mode in 1 0; do
        echo "cedfa8c17271eea3640c28939065542eb158a055a5359630e36ea3605f05db27  $RAW/e/parity/$arm-$mode/signature" | sha256sum -c -
    done
done
dir="$RAW/e/http-$1"
echo "$(date --iso-8601=ns) $1 $control against $candidate"
bash "$here/../native/qwen.sh" "$dir" default "$matrix" "$matrix" "$control-token" "$candidate-token"
cmp "$dir/ids-0.json" "$prior/../qwen-enabled/ids-1.json"
jq -e '.same_greedy_ids and (.trials|length)>=10' "$dir/replay.json" >/dev/null
jq -c '.confirmation // .extended // .screen' "$dir/replay.json"
