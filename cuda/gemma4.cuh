#include <math_constants.h>

// Gemma 4's text-only forward path uses a single ordered stream. Sliding
// layers read both the existing ring and the current chunk before appending
// the chunk, so the first query cannot lose history to a later write.
namespace {
constexpr int gemma_threads = 128;
constexpr int gemma_tile = 64;

struct GemmaWeight {
    const void* data;
    int is_quantized;
};

struct GemmaLayer {
    GemmaWeight query, key, value, attention_output, gate, up, down;
    const float* attention_norm;
    const float* query_norm;
    const float* key_norm;
    const float* post_attention_norm;
    const float* feed_forward_norm;
    const float* post_feed_forward_norm;
    const float* output_scale;
    __half* cache_key;
    __half* cache_value;
    int head_dim, kv_heads, capacity, is_sliding;
};

struct GemmaModel {
    const GemmaLayer* layers;
    GemmaWeight embeddings, output;
    const float* output_norm;
    const float* rope_factors;
    int layer_count, embedding_width, hidden_width, query_heads, vocab_size, sliding_window;
    float epsilon, global_rope_base, sliding_rope_base, logit_softcap;
};

struct GemmaScratch {
    int* tokens;
    float *residual, *normalized, *branch, *query, *key, *value, *attention, *gate, *up;
    __half *chunk_key, *chunk_value;
    float *tiles, *dequantized, *logits;
};

__device__ float gemma_warp_sum(float value) {
    for (int shift = 16; shift > 0; shift /= 2) {
        value += __shfl_down_sync(0xffffffff, value, shift);
    }
    return value;
}

__device__ float gemma_block_sum(float value) {
    __shared__ float sums[gemma_threads / 32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    value = gemma_warp_sum(value);
    if (lane == 0) sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < gemma_threads / 32 ? sums[lane] : 0.0f;
        value = gemma_warp_sum(value);
    }
    if (threadIdx.x == 0) sums[0] = value;
    __syncthreads();
    return sums[0];
}

// GGML Q8_0 uses one FP16 scale and 32 signed values in a 34-byte block.
template <bool Quantized>
__device__ float gemma_weight_at(const void* weights, size_t index) {
    if (Quantized) {
        const int8_t* block = static_cast<const int8_t*>(weights) + (index / 32) * 34;
        return __half2float(*reinterpret_cast<const __half*>(block)) * block[2 + index % 32];
    }
    return __half2float(static_cast<const __half*>(weights)[index]);
}

template <bool Quantized>
__global__ void gemma_gemv(const void* weights, const float* input, float* output, int k) {
    size_t weight_offset = static_cast<size_t>(blockIdx.x) * k;
    const float* row = input + static_cast<size_t>(blockIdx.y) * k;
    float sum = 0.0f;
    for (int index = threadIdx.x; index < k; index += blockDim.x) {
        sum = fmaf(row[index], gemma_weight_at<Quantized>(weights, weight_offset + index), sum);
    }
    sum = gemma_block_sum(sum);
    if (threadIdx.x == 0) output[static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
}

template <bool Quantized>
__global__ void gemma_dequantize(const void* weights, float* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = gemma_weight_at<Quantized>(weights, index);
}

int gemma_project(M40llmCudaContext* ctx, GemmaWeight weight, const float* input,
                  float* output, float* scratch, int rows, int n, int k) {
    cudaStream_t stream = ctx->prefill_stream;
#ifdef M40LLM_HAVE_CUBLAS
    if (rows > 1 && scratch) {
        const int count = n * k;
        if (weight.is_quantized) {
            gemma_dequantize<true><<<(count + 255) / 256, 256, 0, stream>>>(weight.data, scratch, count);
        } else {
            gemma_dequantize<false><<<(count + 255) / 256, 256, 0, stream>>>(weight.data, scratch, count);
        }
        if (cudaPeekAtLastError() != cudaSuccess) return -2;
        const float alpha = 1.0f, beta = 0.0f;
        return cublasSgemm(ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha,
                           scratch, k, input, k, &beta, output, n) == CUBLAS_STATUS_SUCCESS ? 0 : -3;
    }
#else
    (void)scratch;
#endif
    const dim3 grid(n, rows);
    if (weight.is_quantized) {
        gemma_gemv<true><<<grid, gemma_threads, 0, stream>>>(weight.data, input, output, k);
    } else {
        gemma_gemv<false><<<grid, gemma_threads, 0, stream>>>(weight.data, input, output, k);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -2;
}

__global__ void gemma_embedding(GemmaWeight weight, const int* tokens, float* output, int width, float scale) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width) return;
    size_t offset = static_cast<size_t>(tokens[blockIdx.y]) * width + index;
    float value = weight.is_quantized ? gemma_weight_at<true>(weight.data, offset)
                                      : gemma_weight_at<false>(weight.data, offset);
    output[blockIdx.y * width + index] = value * scale;
}

__global__ void gemma_rms(const float* input, const float* weights, float* output, int width, float epsilon) {
    const float* source = input + blockIdx.x * width;
    float* destination = output + blockIdx.x * width;
    float square = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) square = fmaf(source[i], source[i], square);
    float scale = rsqrtf(gemma_block_sum(square) / width + epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        destination[i] = source[i] * scale * (weights ? weights[i] : 1.0f);
    }
}

__global__ void gemma_rope(float* values, const float* factors, int heads,
                           int width, int position, float base) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= width / 2) return;
    int row = blockIdx.y / heads;
    float* head = values + blockIdx.y * width;
    float frequency = powf(base, -2.0f * pair / width);
    float angle = (position + row) * frequency / (factors ? factors[pair] : 1.0f);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    float first = head[pair], second = head[pair + width / 2];
    head[pair] = first * cosine - second * sine;
    head[pair + width / 2] = second * cosine + first * sine;
}

__global__ void gemma_pack_kv(const float* key, const float* value, __half* packed_key,
                              __half* packed_value, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        packed_key[index] = __float2half_rn(key[index]);
        packed_value[index] = __float2half_rn(value[index]);
    }
}

__global__ void gemma_append_kv(GemmaLayer layer, const __half* key, const __half* value,
                                int position) {
    int width = layer.head_dim * layer.kv_heads;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) {
        int slot = (position + blockIdx.y) % layer.capacity;
        layer.cache_key[slot * width + col] = key[blockIdx.y * width + col];
        layer.cache_value[slot * width + col] = value[blockIdx.y * width + col];
    }
}

__device__ const __half* gemma_kv_row(const __half* cache, const __half* chunk,
                                     int token, int position, int capacity, int width) {
    return token < position ? cache + (token % capacity) * width : chunk + (token - position) * width;
}

__global__ void gemma_attention_tiles(GemmaLayer layer, const float* query, const __half* key,
                                       const __half* value, float* summaries, int position,
                                       int window, int query_heads) {
    const int row = blockIdx.y / query_heads;
    const int head = blockIdx.y % query_heads;
    const int width = layer.head_dim;
    const int kv_width = width * layer.kv_heads;
    const int kv_head = head / (query_heads / layer.kv_heads);
    const int end = position + row + 1;
    const int begin = layer.is_sliding ? max(0, end - window) : 0;
    const int first = begin + blockIdx.x * gemma_tile;
    const int length = max(0, min(gemma_tile, end - first));
    const float* q = query + blockIdx.y * width;
    float* tile = summaries + (blockIdx.y * gridDim.x + blockIdx.x) * (width + 2);
    __shared__ float scores[gemma_tile];
    __shared__ float maximum;

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    for (int i = warp; i < length; i += blockDim.x / 32) {
        const __half* k = gemma_kv_row(layer.cache_key, key, first + i, position, layer.capacity, kv_width)
                          + kv_head * width;
        float score = 0.0f;
        for (int d = lane; d < width; d += 32) score = fmaf(q[d], __half2float(k[d]), score);
        score = gemma_warp_sum(score);
        if (lane == 0) scores[i] = score;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        maximum = -CUDART_INF_F;
        for (int i = 0; i < length; ++i) maximum = fmaxf(maximum, scores[i]);
        tile[0] = maximum;
    }
    __syncthreads();
    float probability = threadIdx.x < length ? expf(scores[threadIdx.x] - maximum) : 0.0f;
    if (threadIdx.x < length) scores[threadIdx.x] = probability;
    float sum = gemma_block_sum(probability);
    if (threadIdx.x == 0) tile[1] = sum;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        float weighted = 0.0f;
        for (int i = 0; i < length; ++i) {
            const __half* v = gemma_kv_row(layer.cache_value, value, first + i, position, layer.capacity, kv_width)
                              + kv_head * width;
            weighted = fmaf(scores[i], __half2float(v[d]), weighted);
        }
        tile[d + 2] = weighted;
    }
}

__global__ void gemma_merge_tiles(const float* summaries, float* output, int tiles, int width) {
    extern __shared__ float scales[];
    __shared__ float maximum;
    const int stride = width + 2;
    const float* group = summaries + blockIdx.x * tiles * stride;
    if (threadIdx.x == 0) {
        maximum = -CUDART_INF_F;
        for (int i = 0; i < tiles; ++i) maximum = fmaxf(maximum, group[i * stride]);
    }
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < tiles; i += blockDim.x) {
        const float* tile = group + i * stride;
        scales[i] = expf(tile[0] - maximum);
        sum = fmaf(scales[i], tile[1], sum);
    }
    float denominator = gemma_block_sum(sum);
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        float accumulated = 0.0f;
        for (int i = 0; i < tiles; ++i) {
            accumulated = fmaf(scales[i], group[i * stride + d + 2], accumulated);
        }
        output[blockIdx.x * width + d] = accumulated / denominator;
    }
}

__global__ void gemma_add_residual(float* residual, const float* branch, const float* scale, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) residual[i] = (residual[i] + branch[i]) * (scale ? *scale : 1.0f);
}

__global__ void gemma_gate_gelu(float* gate, const float* up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = gate[i];
        gate[i] = up[i] * (0.5f * x * (1.0f + tanhf(0.7978845608f * x * (1.0f + 0.044715f * x * x))));
    }
}

__global__ void gemma_softcap(float* logits, float cap, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) logits[i] = cap * tanhf(logits[i] / cap);
}

int gemma_forward_layer(M40llmCudaContext* ctx, const GemmaModel& model, const GemmaLayer& layer,
                        const GemmaScratch& scratch, int position, int rows) {
    cudaStream_t stream = ctx->prefill_stream;
    const int embedding = model.embedding_width, hidden = model.hidden_width;
    const int query_width = layer.head_dim * model.query_heads;
    const int kv_width = layer.head_dim * layer.kv_heads;
    const int embedding_count = rows * embedding;
    const int hidden_count = rows * hidden;
    const int kv_count = rows * kv_width;
    const int tiles = ((layer.is_sliding ? min(model.sliding_window, position + rows) : position + rows)
                       + gemma_tile - 1) / gemma_tile;
    const int query_rows = rows * model.query_heads;
    float* temp = scratch.dequantized;
    gemma_rms<<<rows, gemma_threads, 0, stream>>>(scratch.residual, layer.attention_norm, scratch.normalized,
                                                 embedding, model.epsilon);
    if (gemma_project(ctx, layer.query, scratch.normalized, scratch.query, temp, rows, query_width, embedding)
        || gemma_project(ctx, layer.key, scratch.normalized, scratch.key, temp, rows, kv_width, embedding)) return -4;
    const float* value = scratch.key;
    if (layer.value.data) {
        if (gemma_project(ctx, layer.value, scratch.normalized, scratch.value, temp, rows, kv_width, embedding)) return -4;
        value = scratch.value;
    }
    gemma_rms<<<rows * layer.kv_heads, gemma_threads, 0, stream>>>(value, nullptr, scratch.value,
                                                                  layer.head_dim, model.epsilon);
    gemma_rms<<<query_rows, gemma_threads, 0, stream>>>(scratch.query, layer.query_norm, scratch.query,
                                                       layer.head_dim, model.epsilon);
    gemma_rms<<<rows * layer.kv_heads, gemma_threads, 0, stream>>>(scratch.key, layer.key_norm, scratch.key,
                                                                  layer.head_dim, model.epsilon);
    const float* factors = layer.is_sliding ? nullptr : model.rope_factors;
    float base = layer.is_sliding ? model.sliding_rope_base : model.global_rope_base;
    int rope_blocks = (layer.head_dim / 2 + 127) / 128;
    gemma_rope<<<dim3(rope_blocks, query_rows), 128, 0, stream>>>(scratch.query, factors, model.query_heads,
                                                                 layer.head_dim, position, base);
    gemma_rope<<<dim3(rope_blocks, rows * layer.kv_heads), 128, 0, stream>>>(scratch.key, factors, layer.kv_heads,
                                                                            layer.head_dim, position, base);
    gemma_pack_kv<<<(kv_count + 255) / 256, 256, 0, stream>>>(scratch.key, scratch.value,
                                                             scratch.chunk_key, scratch.chunk_value, kv_count);
    gemma_attention_tiles<<<dim3(tiles, query_rows), gemma_threads, 0, stream>>>(
        layer, scratch.query, scratch.chunk_key, scratch.chunk_value, scratch.tiles, position, model.sliding_window, model.query_heads);
    gemma_merge_tiles<<<query_rows, gemma_threads, tiles * sizeof(float), stream>>>(
        scratch.tiles, scratch.attention, tiles, layer.head_dim);
    gemma_append_kv<<<dim3((kv_width + 255) / 256, rows), 256, 0, stream>>>(layer, scratch.chunk_key, scratch.chunk_value, position);
    if (gemma_project(ctx, layer.attention_output, scratch.attention, scratch.branch, temp, rows, embedding, query_width)) return -5;
    gemma_rms<<<rows, gemma_threads, 0, stream>>>(scratch.branch, layer.post_attention_norm, scratch.branch, embedding, model.epsilon);
    gemma_add_residual<<<(embedding_count + 255) / 256, 256, 0, stream>>>(scratch.residual, scratch.branch, nullptr, embedding_count);

    gemma_rms<<<rows, gemma_threads, 0, stream>>>(scratch.residual, layer.feed_forward_norm, scratch.normalized, embedding, model.epsilon);
    if (gemma_project(ctx, layer.gate, scratch.normalized, scratch.gate, temp, rows, hidden, embedding)
        || gemma_project(ctx, layer.up, scratch.normalized, scratch.up, temp, rows, hidden, embedding)) return -6;
    gemma_gate_gelu<<<(hidden_count + 255) / 256, 256, 0, stream>>>(scratch.gate, scratch.up, hidden_count);
    if (gemma_project(ctx, layer.down, scratch.gate, scratch.branch, temp, rows, embedding, hidden)) return -6;
    gemma_rms<<<rows, gemma_threads, 0, stream>>>(scratch.branch, layer.post_feed_forward_norm, scratch.branch, embedding, model.epsilon);
    gemma_add_residual<<<(embedding_count + 255) / 256, 256, 0, stream>>>(scratch.residual, scratch.branch, layer.output_scale, embedding_count);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -2;
}
} // namespace

extern "C" int m40llm_gemma4_forward(
    M40llmCudaContext* ctx, const GemmaModel* model, const GemmaScratch* scratch, int position,
    const int* tokens, int rows, float* logits) {
    if (!ctx || ensure_device(ctx) != 0) return -1;
    cudaStream_t stream = ctx->prefill_stream;
    cudaError_t error = cudaMemcpyAsync(scratch->tokens, tokens, rows * sizeof(int), cudaMemcpyHostToDevice, stream);
    if (error != cudaSuccess) return -2;
    int width = model->embedding_width;
    gemma_embedding<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(
        model->embeddings, scratch->tokens, scratch->residual, width, sqrtf(static_cast<float>(width)));
    int result = 0;
    for (int layer = 0; layer < model->layer_count && result == 0; ++layer) {
        result = gemma_forward_layer(ctx, *model, model->layers[layer], *scratch, position, rows);
    }
    if (result == 0 && logits) {
        gemma_rms<<<1, gemma_threads, 0, stream>>>(
            scratch->residual + (rows - 1) * width, model->output_norm, scratch->normalized, width, model->epsilon);
        result = gemma_project(ctx, model->output, scratch->normalized, scratch->logits, nullptr, 1, model->vocab_size, width);
        if (result == 0) {
            gemma_softcap<<<(model->vocab_size + 255) / 256, 256, 0, stream>>>(
                scratch->logits, model->logit_softcap, model->vocab_size);
            error = cudaMemcpyAsync(logits, scratch->logits, model->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
    }
    cudaError_t completion = cudaStreamSynchronize(stream);
    if (error == cudaSuccess) error = completion;
    if (error != cudaSuccess) {
        fprintf(stderr, "Gemma 4 forward: %s: %s\n", cudaGetErrorName(error), cudaGetErrorString(error));
        return -2;
    }
    return result;
}
