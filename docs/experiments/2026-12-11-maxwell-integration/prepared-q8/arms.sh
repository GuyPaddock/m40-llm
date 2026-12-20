# Source after foundation/server.sh. Call after clear_flags.
select_q8_arm() {
    local family budget
    export M40LLM_Q8_EXECUTION_WEIGHTS=off M40LLM_CUDA_GREEDY_ARGMAX=0
    case "$1" in
        native) return ;;
        token) export M40LLM_CUDA_GREEDY_ARGMAX=1; return ;;
        down) family=down; budget=823 ;;
        down-token) family=down; budget=823; export M40LLM_CUDA_GREEDY_ARGMAX=1 ;;
        joint|joint-token|retained|retained-token|combined|combined-token|packed|packed-token)
            family=down; budget=823
            if [[ $1 == *-token ]]; then export M40LLM_CUDA_GREEDY_ARGMAX=1; fi
            if [[ $1 != packed* ]]; then
                export M40LLM_Q8_FFN_KERNEL=joint-shared-scales-128
                export M40LLM_Q8_FFN_OWNERSHIP=joint-only
                budget=2468
                if [[ $1 == retained* ]]; then
                    export M40LLM_Q8_FFN_OWNERSHIP=retain-split
                    budget=4112
                fi
            fi
            if [[ $1 == packed* || $1 == combined* ]]; then
                export M40LLM_Q8_ATTN_PROJECTIONS=packed-blocks
            fi ;;
        *) echo "Unknown Q8 arm $1" >&2; return 2 ;;
    esac
    export M40LLM_Q8_EXECUTION_WEIGHTS=split M40LLM_Q8_EXECUTION_FAMILIES="$family"
    export M40LLM_Q8_EXECUTION_BUDGET_MB="$budget"
}
