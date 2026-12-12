set -euo pipefail
lock=$(realpath -e ../research-1121/raw/m40-benchmark.lock)
exec 9>>"$lock"
flock -x 9
export M40LLM_ENABLE_NVCC=1 M40LLM_FORCE_M40=1 CUDA_VISIBLE_DEVICES=GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852
export M40LLM_RESEARCH_TINY_MODEL="$HOME/.cache/m40-llm/models/TinyLlama-1.1B-Chat-v1.0.f16.gguf"
export LD_LIBRARY_PATH="/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"
export RUST_TEST_THREADS=1
snap() {
 date --iso-8601=ns
 nvidia-smi --query-gpu=uuid,driver_version,temperature.gpu,clocks.sm,clocks.mem,memory.used,utilization.gpu,pstate --format=csv
 local active
 active=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)
 echo "$active"
 [[ -z "$active" ]]
}
meta() {
 git rev-parse HEAD
 git status --porcelain
 git diff HEAD | sha256sum
 env | grep -E '^(M40LLM_|CUDA_|RUSTFLAGS)' | sort
 nvcc --version
 snap
}
