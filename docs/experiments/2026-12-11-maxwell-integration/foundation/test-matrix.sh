set -euo pipefail
out="$RAW/$1"
shift
source "$(dirname "$0")/device.sh"
export M40LLM_TINYLLAMA_CANARY_MODEL="$M40LLM_RESEARCH_TINY_MODEL" M40LLM_GEMMA4_MODELS="$PWD/.."
[[ $(git rev-parse HEAD) == "$(cat "$out/revision")" && -z "$(git status --porcelain)" ]]
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=500 > "$out/$1.gpu.csv" &
monitor=$!
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_gpu_memory --format=csv --loop-ms=500 > "$out/$1.apps.csv" &
apps=$!
trap 'kill "$monitor" "$apps" || true; wait || true' EXIT
{
echo "76bd2d476450b35a43d294470b091e21d81624a4f3d70d2542c07bd8fbefad93  $M40LLM_RESEARCH_TINY_MODEL"
echo "acaed337ee49878a1037d6f5bb5ddaa2d18fa7e75b3e5d307cdefd7d405c4a40  ../gemma-4-12b-it-Q8_0.gguf"
echo "612de114da757231e1bc9383722b971be97aa29eb1c4c35ef836d6b3c7ed5ad0  ../gemma-4-12b-it-UD-Q8_K_XL.gguf"
} > "$out/$1.models"
sha256sum -c "$out/$1.models"
for tag in "$@"; do
 export M40LLM_ENABLE_CUBLAS=${tag##*-}
 log="$out/$tag.log"
 test ! -e "$log"
 echo "starting $tag"
 {
 meta
 sha256sum -c "$out/$tag.sha256"
 while IFS= read -r exe; do
  echo "$exe --include-ignored --nocapture --test-threads=1"
  "$exe" --include-ignored --nocapture --test-threads=1 </dev/null
 done < "$out/$tag.tests"
 snap
 } > "$log" 2>&1
 awk '/^test result:/{n+=$4;f+=$6;i+=$8}END{print n,"passed",f,"failed",i,"ignored"}' "$log"
done
