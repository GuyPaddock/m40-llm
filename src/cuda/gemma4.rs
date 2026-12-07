use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr::{null, null_mut};

use anyhow::{ensure, Context, Result};

use super::{ffi, CudaContext, DeviceBuffer};
use crate::gemma4::{Gemma4Config, Gemma4Weight};
use crate::gguf::GgmlDType;

pub(crate) const PREFILL_ROWS: usize = 128;
const TILE_TOKENS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeWeight {
    data: *const c_void,
    is_quantized: i32,
}

#[repr(C)]
struct NativeLayer {
    query: NativeWeight,
    key: NativeWeight,
    value: NativeWeight,
    attention_output: NativeWeight,
    gate: NativeWeight,
    up: NativeWeight,
    down: NativeWeight,
    attention_norm: *const f32,
    query_norm: *const f32,
    key_norm: *const f32,
    post_attention_norm: *const f32,
    feed_forward_norm: *const f32,
    post_feed_forward_norm: *const f32,
    output_scale: *const f32,
    cache_key: *mut u16,
    cache_value: *mut u16,
    head_dim: i32,
    kv_heads: i32,
    capacity: i32,
    is_sliding: i32,
}

#[repr(C)]
struct NativeModel {
    layers: *const NativeLayer,
    embeddings: NativeWeight,
    output: NativeWeight,
    output_norm: *const f32,
    rope_factors: *const f32,
    layer_count: i32,
    embedding_width: i32,
    hidden_width: i32,
    query_heads: i32,
    vocab_size: i32,
    sliding_window: i32,
    epsilon: f32,
    global_rope_base: f32,
    sliding_rope_base: f32,
    logit_softcap: f32,
}

#[repr(C)]
struct NativeScratch {
    tokens: *mut i32,
    residual: *mut f32,
    normalized: *mut f32,
    branch: *mut f32,
    query: *mut f32,
    key: *mut f32,
    value: *mut f32,
    attention: *mut f32,
    gate: *mut f32,
    up: *mut f32,
    chunk_key: *mut u16,
    chunk_value: *mut u16,
    tiles: *mut f32,
    dequantized: *mut f32,
    logits: *mut f32,
}

extern "C" {
    fn m40llm_gemma4_forward(
        ctx: *mut ffi::M40llmCudaContext,
        model: *const NativeModel,
        scratch: *const NativeScratch,
        position: i32,
        tokens: *const u32,
        rows: i32,
        logits: *mut f32,
    ) -> i32;
}

/// Owns one text sequence and its CUDA buffers on the selected device.
pub(crate) struct Gemma4Session {
    context: CudaContext,
    model: NativeModel,
    scratch: NativeScratch,
    _layers: Vec<NativeLayer>,
    _buffers: Vec<DeviceBuffer>,
    position: usize,
    capacity: usize,
}

impl Gemma4Session {
    pub(crate) fn load(
        ctx: CudaContext,
        path: &Path,
        payload_offset: u64,
        config: &Gemma4Config,
        capacity: usize,
    ) -> Result<Self> {
        let mut file = File::open(path)?;
        let payload_bytes = file
            .metadata()?
            .len()
            .checked_sub(payload_offset)
            .context("invalid Gemma 4 tensor data offset")?;
        file.seek(SeekFrom::Start(payload_offset))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(usize::try_from(payload_bytes)?)?;
        file.take(payload_bytes).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == payload_bytes,
            "Gemma 4 tensor payload was truncated during load"
        );
        let weights = ctx.upload_weights(&bytes)?.cast::<u8>();
        drop(bytes);

        let weight = |weight: Gemma4Weight| NativeWeight {
            // Config validation checked every tensor's span against the file.
            data: weights.wrapping_add(weight.offset as usize).cast(),
            is_quantized: i32::from(weight.dtype == GgmlDType::Q8_0),
        };
        let vector = |tensor: Gemma4Weight| weight(tensor).data.cast::<f32>();
        let mut buffers = Vec::with_capacity(config.layers.len() + 15);
        let mut layers = Vec::with_capacity(config.layers.len());
        for layer in &config.layers {
            let layer_capacity = if layer.is_sliding {
                capacity.min(config.sliding_window as usize)
            } else {
                capacity
            };
            let elements = layer_capacity * layer.head_dim as usize * layer.kv_heads as usize;
            let cache = allocate::<u16>(&ctx, &mut buffers, elements * 2, "gemma4:layer_kv")?;
            layers.push(NativeLayer {
                query: weight(layer.query),
                key: weight(layer.key),
                value: layer.value.map(weight).unwrap_or(NativeWeight {
                    data: null(),
                    is_quantized: 0,
                }),
                attention_output: weight(layer.attention_output),
                gate: weight(layer.gate),
                up: weight(layer.up),
                down: weight(layer.down),
                attention_norm: vector(layer.attention_norm),
                query_norm: vector(layer.query_norm),
                key_norm: vector(layer.key_norm),
                post_attention_norm: vector(layer.post_attention_norm),
                feed_forward_norm: vector(layer.feed_forward_norm),
                post_feed_forward_norm: vector(layer.post_feed_forward_norm),
                output_scale: layer.output_scale.map(vector).unwrap_or(null()),
                cache_key: cache,
                cache_value: cache.wrapping_add(elements),
                head_dim: layer.head_dim as i32,
                kv_heads: layer.kv_heads as i32,
                capacity: layer_capacity as i32,
                is_sliding: i32::from(layer.is_sliding),
            });
        }

        let embedding = config.embedding_length as usize;
        let hidden = config.feed_forward_length as usize;
        let query_heads = config.query_heads as usize;
        let max_head_dim = config
            .layers
            .iter()
            .map(|layer| layer.head_dim as usize)
            .max()
            .context("empty Gemma 4 layer list")?;
        let max_kv_width = config
            .layers
            .iter()
            .map(|layer| (layer.head_dim * layer.kv_heads) as usize)
            .max()
            .context("empty Gemma 4 layer list")?;
        let rows = PREFILL_ROWS.min(capacity);

        let max_tiles = capacity.div_ceil(TILE_TOKENS);
        let tokens = allocate::<i32>(&ctx, &mut buffers, rows, "gemma4:tokens")?;
        let chunk_key =
            allocate::<u16>(&ctx, &mut buffers, rows * max_kv_width, "gemma4:chunk_key")?;
        let chunk_value = allocate::<u16>(
            &ctx,
            &mut buffers,
            rows * max_kv_width,
            "gemma4:chunk_value",
        )?;
        let mut allocate_f32 = |elements, tag| allocate::<f32>(&ctx, &mut buffers, elements, tag);
        let scratch = NativeScratch {
            tokens,
            chunk_key,
            chunk_value,
            residual: allocate_f32(rows * embedding, "gemma4:residual")?,
            normalized: allocate_f32(rows * embedding, "gemma4:normalized")?,
            branch: allocate_f32(rows * embedding, "gemma4:branch")?,
            query: allocate_f32(rows * query_heads * max_head_dim, "gemma4:query")?,
            key: allocate_f32(rows * max_kv_width, "gemma4:key")?,
            value: allocate_f32(rows * max_kv_width, "gemma4:value")?,
            attention: allocate_f32(rows * query_heads * max_head_dim, "gemma4:attention")?,
            gate: allocate_f32(rows * hidden, "gemma4:gate")?,
            up: allocate_f32(rows * hidden, "gemma4:up")?,
            tiles: allocate_f32(
                rows * query_heads * max_tiles * (max_head_dim + 2),
                "gemma4:tiles",
            )?,
            dequantized: if cfg!(have_cublas) {
                allocate_f32(
                    embedding * hidden.max(query_heads * max_head_dim),
                    "gemma4:dequantized",
                )?
            } else {
                null_mut()
            },
            logits: allocate_f32(config.vocab_size as usize, "gemma4:logits")?,
        };
        let model = NativeModel {
            layers: layers.as_ptr(),
            embeddings: weight(config.embeddings),
            output: weight(config.output),
            output_norm: vector(config.output_norm),
            rope_factors: vector(config.rope_factors),
            layer_count: layers.len() as i32,
            embedding_width: embedding as i32,
            hidden_width: hidden as i32,
            query_heads: query_heads as i32,
            vocab_size: config.vocab_size as i32,
            sliding_window: config.sliding_window as i32,
            epsilon: config.rms_epsilon,
            global_rope_base: config.global_rope_base,
            sliding_rope_base: config.sliding_rope_base,
            logit_softcap: config.logit_softcap,
        };
        Ok(Self {
            context: ctx,
            model,
            scratch,
            _layers: layers,
            _buffers: buffers,
            capacity,
            position: 0,
        })
    }

    pub(crate) fn forward(&mut self, tokens: &[u32], logits: Option<&mut [f32]>) -> Result<()> {
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= PREFILL_ROWS
                && self.position + tokens.len() <= self.capacity,
            "Gemma 4 input exceeds its CUDA chunk or context capacity"
        );
        ensure!(
            tokens
                .iter()
                .all(|&token| token < self.model.vocab_size as u32),
            "Gemma 4 token ID exceeds vocabulary"
        );
        let logits_ptr = match logits {
            Some(values) => {
                ensure!(
                    values.len() == self.model.vocab_size as usize,
                    "invalid Gemma 4 logits destination"
                );
                values.as_mut_ptr()
            }
            None => null_mut(),
        };
        let _guard = self.context.inner.lock.lock().unwrap();
        // The FFI call synchronizes before returning. Input tokens, output
        // logits, and every CUDA allocation remain live for the call.
        let code = unsafe {
            m40llm_gemma4_forward(
                self.context.inner.raw.as_ptr(),
                &self.model,
                &self.scratch,
                self.position as i32,
                tokens.as_ptr(),
                tokens.len() as i32,
                logits_ptr,
            )
        };
        ensure!(
            code == 0,
            "Gemma 4 CUDA forward failed at position {}: {code}",
            self.position
        );
        self.position += tokens.len();
        Ok(())
    }
}

fn allocate<T>(
    ctx: &CudaContext,
    buffers: &mut Vec<DeviceBuffer>,
    count: usize,
    tag: &str,
) -> Result<*mut T> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .context("Gemma 4 workspace size overflow")?;
    let buffer = DeviceBuffer::new_tagged(ctx, bytes, tag)?;
    let ptr = buffer.as_mut_ptr().cast::<T>();
    buffers.push(buffer);
    Ok(ptr)
}

#[cfg(test)]
#[path = "gemma4_tests.rs"]
mod tests;
