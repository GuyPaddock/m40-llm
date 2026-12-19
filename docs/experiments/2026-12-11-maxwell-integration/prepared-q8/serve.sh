#!/usr/bin/env bash
# Run from the prepared-Q8 worktree, after the correctness and operator gates.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
matrix="$RAW/d/serving-build"
prior="$RAW/c/combined"
test "$(cat "$prior/revision")" = 8cd79fd6b2ca3be308963f97b687e94f2f4541fd
git diff --exit-code 4a2d7718756ff75b069f9a1c325f846f74aefc0e HEAD -- src cuda Cargo.lock Cargo.toml build.rs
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
    predecessor) base="$prior"; control=native; candidate=native ;;
    *) base="$matrix"; control=${2:?baseline arm}; candidate=${3:?candidate arm} ;;
esac
test -f "$matrix/built"
dir="$RAW/d/$1"
echo "$(date --iso-8601=ns) $1 $control against $candidate"
bash "$here/../native/qwen.sh" "$dir" default "$matrix" "$base" "$control" "$candidate"
cmp "$dir/ids-0.json" "$prior/../qwen-default/ids-1.json"
jq -e '.same_greedy_ids and (.trials|length)>=10' "$dir/replay.json" >/dev/null
jq -c '.confirmation // .extended // .screen' "$dir/replay.json"
