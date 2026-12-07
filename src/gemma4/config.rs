use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;

use crate::gguf::{GgmlDType, GgufModel, GgufScalar, GgufTensor, GgufValue};

#[derive(Clone, Copy, Debug)]
pub struct Gemma4Weight {
    /// Offset from the start of the GGUF tensor payload.
    pub offset: u64,
    pub dtype: GgmlDType,
}

#[derive(Debug)]
pub struct Gemma4Layer {
    pub head_dim: u32,
    pub kv_heads: u32,
    pub is_sliding: bool,
    pub attention_norm: Gemma4Weight,
    pub query: Gemma4Weight,
    pub key: Gemma4Weight,
    pub value: Option<Gemma4Weight>,
    pub query_norm: Gemma4Weight,
    pub key_norm: Gemma4Weight,
    pub attention_output: Gemma4Weight,
    pub post_attention_norm: Gemma4Weight,
    pub feed_forward_norm: Gemma4Weight,
    pub gate: Gemma4Weight,
    pub up: Gemma4Weight,
    pub down: Gemma4Weight,
    pub post_feed_forward_norm: Gemma4Weight,
    pub output_scale: Option<Gemma4Weight>,
}

#[derive(Debug)]
pub struct Gemma4Config {
    pub context_length: u32,
    pub embedding_length: u32,
    pub feed_forward_length: u32,
    pub query_heads: u32,
    pub sliding_window: u32,
    pub rms_epsilon: f32,
    pub global_rope_base: f32,
    pub sliding_rope_base: f32,
    pub logit_softcap: f32,
    pub vocab_size: u32,
    pub embeddings: Gemma4Weight,
    pub output: Gemma4Weight,
    pub output_norm: Gemma4Weight,
    pub rope_factors: Gemma4Weight,
    pub layers: Vec<Gemma4Layer>,
}

impl Gemma4Config {
    /// Read the dense 12B text layout and check all required tensor spans
    /// before a caller allocates or uploads weights.
    pub fn from_gguf(model: &GgufModel, file_len: u64) -> Result<Self> {
        let metadata = &model.metadata;
        ensure!(
            metadata
                .get("general.architecture")
                .and_then(GgufValue::as_str)
                == Some("gemma4"),
            "expected a Gemma 4 GGUF"
        );
        let context_length = read_u32(metadata, "context_length")?;
        let embedding_length = read_u32(metadata, "embedding_length")?;
        let feed_forward_length = read_u32(metadata, "feed_forward_length")?;
        let query_heads = read_u32(metadata, "attention.head_count")?;
        let layer_count = read_u32(metadata, "block_count")? as usize;
        ensure!(
            (
                layer_count,
                embedding_length,
                feed_forward_length,
                query_heads
            ) == (48, 3840, 15360, 16)
                && read_u32(metadata, "attention.shared_kv_layers")? == 0
                && read_u32(metadata, "embedding_length_per_layer_input")? == 0,
            "expected the dense Gemma 4 12B text model"
        );

        let global_head_dim = read_u32(metadata, "attention.key_length")?;
        let sliding_head_dim = read_u32(metadata, "attention.key_length_swa")?;
        let sliding_window = read_u32(metadata, "attention.sliding_window")?;
        ensure!(
            (global_head_dim, sliding_head_dim, sliding_window) == (512, 256, 1024)
                && read_u32(metadata, "attention.value_length")? == global_head_dim
                && read_u32(metadata, "attention.value_length_swa")? == sliding_head_dim
                && read_u32(metadata, "rope.dimension_count")? == global_head_dim
                && read_u32(metadata, "rope.dimension_count_swa")? == sliding_head_dim,
            "unsupported Gemma 4 attention dimensions"
        );
        let pattern = read_array(metadata, "gemma4.attention.sliding_window_pattern")?;
        let kv_heads = read_array(metadata, "gemma4.attention.head_count_kv")?;
        ensure!(
            pattern.len() == layer_count && kv_heads.len() == layer_count,
            "invalid Gemma 4 per-layer attention metadata"
        );
        let vocab_size = u32::try_from(read_array(metadata, "tokenizer.ggml.tokens")?.len())?;
        ensure!(
            vocab_size > 0 && context_length > 0,
            "empty Gemma 4 vocabulary or context"
        );
        let tensors = model
            .tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor))
            .collect();
        let weights = Weights {
            tensors,
            payload_len: file_len
                .checked_sub(model.data_offset)
                .context("GGUF payload exceeds file length")?,
        };
        ensure!(
            weights.tensors.len() == model.tensors.len(),
            "duplicate GGUF tensor name"
        );
        let embeddings = weights.matrix("token_embd.weight", embedding_length, vocab_size)?;
        let output = if weights.tensors.contains_key("output.weight") {
            weights.matrix("output.weight", embedding_length, vocab_size)?
        } else {
            embeddings
        };
        let mut layers = Vec::with_capacity(layer_count);
        for (index, (sliding, kv_heads)) in pattern.iter().zip(kv_heads).enumerate() {
            let GgufScalar::Bool(is_sliding) = *sliding else {
                bail!("invalid Gemma 4 sliding attention flag at layer {index}");
            };
            let kv_heads = scalar_u32(kv_heads).context("invalid Gemma 4 KV head count")?;
            let head_dim = if is_sliding {
                sliding_head_dim
            } else {
                global_head_dim
            };
            ensure!(
                kv_heads == if is_sliding { 8 } else { 1 },
                "unsupported KV head count at layer {index}"
            );
            let query_width = head_dim * query_heads;
            let kv_width = head_dim * kv_heads;
            let name = |tensor: &str| format!("blk.{index}.{tensor}.weight");
            let value_name = name("attn_v");
            let value = if weights.tensors.contains_key(value_name.as_str()) {
                Some(weights.matrix(&value_name, embedding_length, kv_width)?)
            } else {
                ensure!(!is_sliding, "missing Gemma 4 tensor {value_name}");
                None
            };
            let scale_name = name("layer_output_scale");
            let output_scale = if weights.tensors.contains_key(scale_name.as_str()) {
                Some(weights.vector(&scale_name, 1)?)
            } else {
                None
            };
            layers.push(Gemma4Layer {
                head_dim,
                kv_heads,
                is_sliding,
                value,
                output_scale,
                attention_norm: weights.vector(&name("attn_norm"), embedding_length)?,
                query: weights.matrix(&name("attn_q"), embedding_length, query_width)?,
                key: weights.matrix(&name("attn_k"), embedding_length, kv_width)?,
                query_norm: weights.vector(&name("attn_q_norm"), head_dim)?,
                key_norm: weights.vector(&name("attn_k_norm"), head_dim)?,
                attention_output: weights.matrix(
                    &name("attn_output"),
                    query_width,
                    embedding_length,
                )?,
                post_attention_norm: weights
                    .vector(&name("post_attention_norm"), embedding_length)?,
                feed_forward_norm: weights.vector(&name("ffn_norm"), embedding_length)?,
                gate: weights.matrix(&name("ffn_gate"), embedding_length, feed_forward_length)?,
                up: weights.matrix(&name("ffn_up"), embedding_length, feed_forward_length)?,
                down: weights.matrix(&name("ffn_down"), feed_forward_length, embedding_length)?,
                post_feed_forward_norm: weights.vector(&name("post_ffw_norm"), embedding_length)?,
            });
        }
        Ok(Self {
            context_length,
            embedding_length,
            feed_forward_length,
            query_heads,
            sliding_window,
            vocab_size,
            embeddings,
            output,
            layers,
            rms_epsilon: read_positive_f32(metadata, "attention.layer_norm_rms_epsilon")?,
            global_rope_base: read_positive_f32(metadata, "rope.freq_base")?,
            sliding_rope_base: read_positive_f32(metadata, "rope.freq_base_swa")?,
            logit_softcap: read_positive_f32(metadata, "final_logit_softcapping")?,
            output_norm: weights.vector("output_norm.weight", embedding_length)?,
            rope_factors: weights.vector("rope_freqs.weight", global_head_dim / 2)?,
        })
    }
}

struct Weights<'model> {
    tensors: HashMap<&'model str, &'model GgufTensor>,
    payload_len: u64,
}

impl Weights<'_> {
    fn matrix(&self, name: &str, columns: u32, rows: u32) -> Result<Gemma4Weight> {
        self.validate(name, &[u64::from(columns), u64::from(rows)])
    }

    fn vector(&self, name: &str, count: u32) -> Result<Gemma4Weight> {
        self.validate(name, &[u64::from(count)])
    }

    fn validate(&self, name: &str, shape: &[u64]) -> Result<Gemma4Weight> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing Gemma 4 tensor {name}"))?;
        ensure!(
            tensor.shape == shape,
            "Gemma 4 tensor {name} has shape {:?}, expected {shape:?}",
            tensor.shape
        );
        let bytes = match tensor.dtype {
            GgmlDType::F32 if shape.len() == 1 => shape[0] * 4,
            GgmlDType::F16 if shape.len() == 2 => shape[0] * shape[1] * 2,
            GgmlDType::Q8_0 if shape.len() == 2 && shape[0].is_multiple_of(32) => {
                shape[0] / 32 * 34 * shape[1]
            }
            _ => bail!("unsupported Gemma 4 dtype {:?} for {name}", tensor.dtype),
        };
        ensure!(
            tensor.offset.is_multiple_of(32)
                && tensor
                    .offset
                    .checked_add(bytes)
                    .is_some_and(|end| end <= self.payload_len),
            "invalid Gemma 4 tensor span for {name}"
        );
        Ok(Gemma4Weight {
            offset: tensor.offset,
            dtype: tensor.dtype,
        })
    }
}

pub(super) fn read_array<'a>(
    metadata: &'a HashMap<String, GgufValue>,
    key: &str,
) -> Result<&'a [GgufScalar]> {
    match metadata.get(key) {
        Some(GgufValue::Array(values)) => Ok(values),
        _ => bail!("missing or invalid GGUF array {key}"),
    }
}

pub(super) fn scalar_u32(value: &GgufScalar) -> Option<u32> {
    match *value {
        GgufScalar::U32(value) => Some(value),
        GgufScalar::I32(value) => value.try_into().ok(),
        _ => None,
    }
}

fn read_u32(metadata: &HashMap<String, GgufValue>, field: &str) -> Result<u32> {
    let key = format!("gemma4.{field}");
    if let Some(GgufValue::Scalar(value)) = metadata.get(&key) {
        return scalar_u32(value).with_context(|| format!("invalid {key}"));
    }
    bail!("missing Gemma 4 metadata {key}")
}

fn read_positive_f32(metadata: &HashMap<String, GgufValue>, field: &str) -> Result<f32> {
    let key = format!("gemma4.{field}");
    if let Some(GgufValue::Scalar(GgufScalar::F32(value))) = metadata.get(&key) {
        ensure!(value.is_finite() && *value > 0.0, "invalid {key}");
        return Ok(*value);
    }
    bail!("missing Gemma 4 metadata {key}")
}
