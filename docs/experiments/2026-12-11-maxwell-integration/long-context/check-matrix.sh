#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
matrix=${1:?matrix}
bash "$here/../foundation/audit-matrix.sh" "$matrix"
for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
    log="$matrix/$tag.log"
    for mode in Off BlockSelectExact; do
        for repeat in 0 1; do
            grep -qF "repeat=$repeat mode=$mode " "$log"
        done
    done
    grep -qF 'projections=252' "$log"
    for n in 65 2060 8197; do
        grep -qF "historical=$n current=$((n+1)) suffix_exact=true" "$log"
    done
    grep -q 'capacity=8449 comparisons=22 unequal_elements=0 guards_inputs_cleanup=pass' "$log"
    grep -q 'capacity=8193 comparisons=30 unequal_elements=0 guards_inputs_cleanup=pass' "$log"
    grep -q '^test extended_head128_matches_scalar_and_reference ' "$log"
    grep -q '^test qwen_dense_request ' "$log"
    grep '^{"kind":"state"' "$log" | jq -es 'length==1 and .[0].positions==576 and .[0].rows==512 and
        .[0].logits=="4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733" and
        .[0].valid_kv=="338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be"' > /dev/null
done
