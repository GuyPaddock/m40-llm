# Source after foundation/server.sh. Call after clear_flags.
select_q8_arm() {
    local family budget
    export M40LLM_Q8_EXECUTION_WEIGHTS=off M40LLM_CUDA_GREEDY_ARGMAX=0
    case "$1" in
        native) return ;;
        token) export M40LLM_CUDA_GREEDY_ARGMAX=1; return ;;
        down) family=down; budget=823 ;;
        down-token) family=down; budget=823; export M40LLM_CUDA_GREEDY_ARGMAX=1 ;;
        joint|joint-token)
            family=down; budget=2468
            export M40LLM_Q8_FFN_KERNEL=joint-shared-scales-128
            export M40LLM_Q8_FFN_OWNERSHIP=joint-only
            if [[ $1 == joint-token ]]; then export M40LLM_CUDA_GREEDY_ARGMAX=1; fi ;;
        *) echo "Unknown Q8 arm $1" >&2; return 2 ;;
    esac
    export M40LLM_Q8_EXECUTION_WEIGHTS=split M40LLM_Q8_EXECUTION_FAMILIES="$family"
    export M40LLM_Q8_EXECUTION_BUDGET_MB="$budget"
}
