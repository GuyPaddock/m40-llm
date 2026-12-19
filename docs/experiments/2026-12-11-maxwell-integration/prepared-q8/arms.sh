# Source after foundation/server.sh. Call after clear_flags.
select_q8_arm() {
    local family budget
    export M40LLM_Q8_EXECUTION_WEIGHTS=off M40LLM_CUDA_GREEDY_ARGMAX=0
    case "$1" in
        native) return ;;
        token) export M40LLM_CUDA_GREEDY_ARGMAX=1; return ;;
        down) family=down; budget=823 ;;
        down-token) family=down; budget=823; export M40LLM_CUDA_GREEDY_ARGMAX=1 ;;
        head) family=vocabulary; budget=316 ;;
        both|both-token)
            family=down,vocabulary; budget=1138
            if [[ "$1" == both-token ]]; then export M40LLM_CUDA_GREEDY_ARGMAX=1; fi ;;
        *) echo "Unknown Q8 arm $1" >&2; return 2 ;;
    esac
    export M40LLM_Q8_EXECUTION_WEIGHTS=split M40LLM_Q8_EXECUTION_FAMILIES="$family"
    export M40LLM_Q8_EXECUTION_BUDGET_MB="$budget"
}
