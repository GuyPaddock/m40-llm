// Single Qwen row. One 34-byte block per active lane preserves the
// native dot-product order. All GGUF block starts are 2-byte aligned.
namespace q8_packed {
template<int Columns>
__device__ __forceinline__ void project(const float* x, const uint16_t* weights,
    float* output, int first) {
    constexpr int blocks = 2048 / 32;
    const int t = threadIdx.x;
    __shared__ float partial[Columns][128];
    #pragma unroll
    for (int c = 0; c < Columns; ++c) {
        float sum = 0.0f;
        if (t < blocks) {
            const uint16_t* block = weights + ((first + c) * blocks + t) * 17;
            const float scale = __half2float(__ushort_as_half(block[0]));
            #pragma unroll
            for (int pair = 0; pair < 16; ++pair) {
                const uint16_t codes = block[pair + 1];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int8_t code = static_cast<int8_t>(codes >> (8 * i));
                    sum += x[t * 32 + 2 * pair + i] * (static_cast<float>(code) * scale);
                }
            }
        }
        partial[c][t] = sum;
    }
    __syncthreads();
    if (t < 32) {
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const float sum = q8_compound::reduce128(partial[c], t);
            if (t == 0) output[first + c] = sum;
        }
    }
}

__global__ void qkv(const float* x, const uint16_t* wq, const uint16_t* wk,
    const uint16_t* wv, float* q, float* k, float* v) {
    const int col = blockIdx.x;
    if (col < 2048) project<1>(x, wq, q, col);
    else if (col < 2304) project<1>(x, wk, k, col - 2048);
    else project<1>(x, wv, v, col - 2304);
}

__global__ void out(const float* x, const uint16_t* wo, float* y) {
    project<4>(x, wo, y, 4 * blockIdx.x);
}

template<class T> static bool valid(const T* p) {
    return p && reinterpret_cast<uintptr_t>(p) % alignof(T) == 0;
}
} // namespace q8_packed

extern "C" int m40llm_q8_packed_qkv(M40llmCudaContext* ctx, const float* x,
    const uint16_t* wq, const uint16_t* wk, const uint16_t* wv,
    float* q, float* k, float* v) {
    using q8_packed::valid;
    if (!ctx || !valid(x) || !valid(wq) || !valid(wk) || !valid(wv) ||
        !valid(q) || !valid(k) || !valid(v)) return -1;
    if (ensure_device(ctx) != 0) return -2;
    q8_packed::qkv<<<2560, 128, 0, ctx->prefill_stream>>>(x, wq, wk, wv, q, k, v);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" int m40llm_q8_packed_out(M40llmCudaContext* ctx, const float* x,
    const uint16_t* wo, float* y) {
    using q8_packed::valid;
    if (!ctx || !valid(x) || !valid(wo) || !valid(y)) return -1;
    if (ensure_device(ctx) != 0) return -2;
    q8_packed::out<<<512, 128, 0, ctx->prefill_stream>>>(x, wo, y);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
