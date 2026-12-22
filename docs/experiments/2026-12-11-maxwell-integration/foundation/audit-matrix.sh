#!/usr/bin/env bash
# Reconcile actual invocations against Cargo's executable inventory.
set -euo pipefail
cd "$1"
test -f built
test ! -s status
grep -q 'test_reported_gemma4_12b_ggufs_match_reference_metadata ... ok' cpu.log
awk '/^test result:/{p+=$4;f+=$6;i+=$8}END{print "cpu",p,"passed",f,"failed",i,"ignored"; exit !(p>0 && !f && !i)}' cpu.log
for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
    log=$tag.log
    cmp "$tag.tests" <(awk '/^target.* --include-ignored --nocapture --test-threads=1$/{print $1}' "$log")
    [[ $(wc -l < "$tag.tests") == "$(grep -c '^test result: ok' "$log")" ]]
    [[ $(grep -c 'test long_context_needle_retrieval_quality_smoke .*set M40LLM_LONG_CONTEXT_RETRIEVAL_MODEL=' "$log") == 1 ]]
    if grep -Ei 'FAILED$|skipping[: ]|panicked|: FAILED\.' "$log"; then exit 1; fi
    for fixture in test_q8_eviction_preserves_independent_scales test_f16_projection_survives_allocation_failure \
        test_repeated_gguf_upload_is_ready_for_f16_projection test_reported_gemma4_12b_ggufs_match_reference_metadata \
        test_gemma4_chunk_keeps_rest_of_sliding_window tinyllama_stock_quotes_prompt_multi_seed_sanity \
        tinyllama_stock_quotes_prompt_seeded_anchor; do
        grep -q "^test .*$fixture " "$log"
    done
    grep -q 'capacity=8193 comparisons=56 unequal_elements=0 guards_inputs_cleanup=pass' "$log"
    grep -q 'capacity=129 comparisons=96 unequal_elements=0 guards_inputs_cleanup=pass' "$log"
    expected=$((8 * ${tag##*-}))
    grep -q "^replayed=$expected differing_logits=0 differing_kv=0 " "$log"
    [[ $(grep -c '^positions=.* logits=32000 differing_logits=0 .* differing_kv=0' "$log") == 8 ]]
    [[ $(grep -c '^\[tinyllama_canary\] full-layer forward enabled layers=22' "$log") == 4 ]]
    awk -v tag="$tag" '/^test result:/{p+=$4;f+=$6;i+=$8}END{
        print tag,p,"reported passes",p-1,"after excluding the unconfigured retrieval case",f,"failed",i,"ignored"
        exit !(p>1 && !f && !i)
    }' "$log"
done
awk -F', ' 'NR==FNR{allowed[$1]=1;next} FNR>1{
    if($3=="[No data]") missing++
    if((!($3 in allowed) && $3!="[No data]") || seen[$1]++){print "unexpected or concurrent GPU owner",$0;bad=1}
    count++
} END {print count,"compute process samples",missing+0,"without a process name";exit (bad || count==0)}' <(cat *.tests) cuda,server-1.apps.csv
