// The four 32-thread warps publish one partial per whole Q8 block.
// The first warp then finishes the native 64,32,...,1 halving tree.
namespace q8_compound {
__device__ __forceinline__ float reduce128(const float* partial, int lane) {
    float sum = (partial[lane] + partial[lane + 64]) +
                (partial[lane + 32] + partial[lane + 96]);
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, sum, step);
        if (lane < step) sum += other;
    }
    return sum;
}

__global__ void joint_gate_up(const float* __restrict__ x,
    const uint32_t* __restrict__ scales, const uint2* __restrict__ words,
    float* __restrict__ gate, float* __restrict__ up,
    float* __restrict__ hidden, int blocks) {
    const int t = threadIdx.x;
    const size_t block = static_cast<size_t>(blockIdx.x) * blocks + t;
    __shared__ float gate_scale[128], up_scale[128];
    __shared__ float gate_sum[128], up_sum[128];
    if (t < blocks) {
        const uint32_t pair = scales[block];
        gate_scale[t] = __half2float(__ushort_as_half(static_cast<unsigned short>(pair)));
        up_scale[t] = __half2float(__ushort_as_half(static_cast<unsigned short>(pair >> 16)));
    }
    __syncthreads();
    float g = 0.0f, u = 0.0f;
    if (t < blocks) {
        const float gs = gate_scale[t], us = up_scale[t];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint2 q = words[block * 8 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = x[t * 32 + j * 4 + i];
                g += a * (static_cast<float>(static_cast<int8_t>(q.x >> (8 * i))) * gs);
                u += a * (static_cast<float>(static_cast<int8_t>(q.y >> (8 * i))) * us);
            }
        }
    }
    gate_sum[t] = g;
    up_sum[t] = u;
    __syncthreads();
    if (t < 32) {
        g = reduce128(gate_sum, t);
        u = reduce128(up_sum, t);
        if (t == 0) {
            gate[blockIdx.x] = g;
            up[blockIdx.x] = u;
            hidden[blockIdx.x] = (g / (1.0f + expf(-g))) * u;
        }
    }
}
} // namespace q8_compound

extern "C" int m40llm_q8_joint(M40llmCudaContext* ctx, const float* x,
    const uint32_t* scales, const uint2* words, float* gate, float* up,
    float* hidden, int n, int k) {
    if (!ctx || !x || !scales || !words || !gate || !up || !hidden) return -1;
    if (k <= 0 || k % 32 || k > 4096 || n <= 0) return -2;
    if (reinterpret_cast<uintptr_t>(scales) % alignof(uint32_t) ||
        reinterpret_cast<uintptr_t>(words) % alignof(uint2) ||
        reinterpret_cast<uintptr_t>(x) % alignof(float) ||
        reinterpret_cast<uintptr_t>(gate) % alignof(float) ||
        reinterpret_cast<uintptr_t>(up) % alignof(float) ||
        reinterpret_cast<uintptr_t>(hidden) % alignof(float)) return -3;
    if (ensure_device(ctx) != 0) return -4;
    q8_compound::joint_gate_up<<<n, 128, 0, ctx->prefill_stream>>>(
        x, scales, words, gate, up, hidden, k / 32);
    return cudaGetLastError() == cudaSuccess ? 0 : -5;
}
