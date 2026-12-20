#!/usr/bin/env bash
# Compile the exact staged server tree without touching the GPU.
set -euo pipefail
build=$(realpath -m "${1:?new build directory}")
source scripts/dev-env.sh
git diff --quiet
test -z "$(git ls-files --others --exclude-standard)"
mkdir "$build"
git rev-parse HEAD > "$build/input-revision"
git status --porcelain > "$build/input-status"
git diff --binary HEAD > "$build/sources.patch"
export M40LLM_ENABLE_NVCC=1 RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
for mode in 1 0; do
    export M40LLM_ENABLE_CUBLAS=$mode CARGO_TARGET_DIR="target/$mode"
    cargo clippy --locked --features cuda,server --all-targets -- -D warnings \
        > "$build/$mode.clippy" 2>&1
    cargo test --locked --release --features cuda,server --lib --no-run \
        > "$build/$mode.build" 2>&1
    exe=$(sed -nE 's%^ +Executable .*\((target.*/deps/m40_llm-[a-f0-9]+)\)%\1%p' "$build/$mode.build")
    test -x "$exe"
    cp -p "$exe" "$build/server-tests-$mode"
    "$build/server-tests-$mode" server::scheduler_metrics::tests:: --test-threads=1 \
        > "$build/$mode.metrics-tests" 2>&1
    rg 'test result: ok. 2 passed' "$build/$mode.metrics-tests"
done
export M40LLM_ENABLE_CUBLAS=1 CARGO_TARGET_DIR=target/1
cargo build --locked --release --features cuda,server --bin m40-llm > "$build/server.build" 2>&1
cp -p "$CARGO_TARGET_DIR/release/m40-llm" "$build/m40-llm"
cp -p "$build/server-tests-1" "$build/server-tests"
cuobjdump -lelf "$build/m40-llm" > "$build/server.cubins"
rg sm_52 "$build/server.cubins"
git diff --binary HEAD | cmp - "$build/sources.patch"
(cd "$build" && sha256sum m40-llm server-tests server-tests-0 server-tests-1 > SHA256SUMS)
