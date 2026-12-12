set -euo pipefail
out="$RAW/$1"
mkdir "$out"
git rev-parse HEAD > "$out/revision"
git status --porcelain > "$out/status"
test ! -s "$out/status"
export M40LLM_GEMMA4_MODELS="$PWD/.."
exec > "$out/build.log" 2>&1
set -x
rustc --version
nvcc --version
echo "$RUSTFLAGS"
cargo fmt --all -- --check
cargo build --locked --no-default-features
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo test --locked --no-default-features -- --include-ignored --test-threads=1 > "$out/cpu.log" 2>&1
for f in cuda,server cuda; do
 for b in 1 0; do
  export CARGO_TARGET_DIR=target/$b M40LLM_ENABLE_CUBLAS=$b M40LLM_ENABLE_NVCC=1
  tag=$f-$b
  cargo clippy --locked --features "$f" --all-targets -- -D warnings
  cargo test --release --locked --features "$f" --no-run > "$out/$tag.build" 2>&1
  cargo build --release --locked --features "$f" --bin m40-llm
  cp "$CARGO_TARGET_DIR/release/m40-llm" "$out/$tag.bin"
  cuobjdump -lelf "$out/$tag.bin" | grep sm_52
  sed -nE 's/^ +Executable .*\((target[^)]+)\)$/\1/p' "$out/$tag.build" > "$out/$tag.tests"
  test -s "$out/$tag.tests"
  sha256sum "$out/$tag.bin" $(cat "$out/$tag.tests") > "$out/$tag.sha256"
 done
done
git status --porcelain
touch "$out/built"
