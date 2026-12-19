// Each output follows the GGUF single-row path's exact FP32 accumulation.
// The eight-value variant is a research-only arithmetic negative control.
template<int Group>
__global__ void q8_split_row(
    const float* __restrict__ x, const __half* __restrict__ scales,
    const int8_t* __restrict__ codes, float* __restrict__ y, int n, int k) {
    const int col = blockIdx.x * 4;
    const int tid = threadIdx.x;
    float acc[4] = {};
    for (int task = tid; task < k / Group; task += blockDim.x) {
        const int first = task * Group;
        #pragma unroll
        for (int offset = 0; offset < Group; offset += 8) {
            float activation[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) activation[j] = x[first + offset + j];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (col + c < n) {
                    const size_t base = static_cast<size_t>(col + c) * k + first;
                    const float scale = __half2float(scales[base / 32]);
                    const uint2 packed = *reinterpret_cast<const uint2*>(codes + base + offset);
                    const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[c] += activation[j] * (static_cast<float>(q[j]) * scale);
                }
            }
        }
    }
    // Keep even the lanes of incomplete tiles at every barrier.
    extern __shared__ float q8_split_sum[];
    #pragma unroll
    for (int c = 0; c < 4; ++c) q8_split_sum[c * blockDim.x + tid] = acc[c];
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride; stride >>= 1) {
        if (tid < stride) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int i = c * blockDim.x + tid;
                q8_split_sum[i] += q8_split_sum[i + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            if (col + c < n) y[col + c] = q8_split_sum[c * blockDim.x];
    }
}

extern "C" int m40llm_q8_split_row(
    M40llmCudaContext* ctx, const float* x, const __half* scales,
    const int8_t* codes, float* y, int n, int k, int sync, int group) {
    if (!ctx || !x || !scales || !codes || !y) return -1;
    if (reinterpret_cast<uintptr_t>(x) % alignof(float) ||
        reinterpret_cast<uintptr_t>(y) % alignof(float) ||
        reinterpret_cast<uintptr_t>(scales) % alignof(__half) ||
        reinterpret_cast<uintptr_t>(codes) % alignof(uint2)) return -2;
    if (n <= 0 || k <= 0 || k % 32 || (group != 32 && group != 8)) return -3;
    const int threads = k / 32 <= 128 ? 128 : 256;
    const int grid = 1 + (n - 1) / 4;
    const size_t bytes = 4 * threads * sizeof(float);
    if (group == 32) {
        q8_split_row<32><<<grid, threads, bytes, ctx->prefill_stream>>>(x, scales, codes, y, n, k);
    } else {
        q8_split_row<8><<<grid, threads, bytes, ctx->prefill_stream>>>(x, scales, codes, y, n, k);
    }
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (sync && cudaStreamSynchronize(ctx->prefill_stream) != cudaSuccess) return -5;
    return 0;
}
