use super::*;
use crate::gemma4::Gemma4Layer;
use half::f16;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

const EPSILON: f32 = 1e-6;
const SOFTCAP: f32 = 30.0;
const TOKENS: [u32; 5] = [0, 1, 2, 0, 1];
const EMBEDDINGS: [[f32; 2]; 3] = [[1.0, 2.0], [2.0, -1.0], [-1.0, 0.5]];

struct TestWeights(PathBuf);

impl Drop for TestWeights {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn append_weights(bytes: &mut Vec<u8>, values: &[f32], dtype: GgmlDType) -> Gemma4Weight {
    let offset = bytes.len() as u64;
    for &value in values {
        if dtype == GgmlDType::F16 {
            bytes.extend_from_slice(&f16::from_f32(value).to_le_bytes());
        } else {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Gemma4Weight { offset, dtype }
}

fn create_model() -> Result<(TestWeights, Gemma4Config)> {
    let path = std::env::temp_dir().join(format!(
        "m40-gemma4-attention-{}.weights",
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)?;
    let path = TestWeights(path);
    let mut data = Vec::new();
    let embeddings = append_weights(&mut data, EMBEDDINGS.as_flattened(), GgmlDType::F16);
    let identity = append_weights(&mut data, &[1.0, 0.0, 0.0, 1.0], GgmlDType::F16);
    let zero = append_weights(&mut data, &[0.0; 4], GgmlDType::F16);
    let norm = append_weights(&mut data, &[1.0, 1.0], GgmlDType::F32);
    let rope_factors = append_weights(&mut data, &[1.0], GgmlDType::F32);
    file.write_all(&data)?;
    let layers = [true, false]
        .into_iter()
        .map(|is_sliding| Gemma4Layer {
            head_dim: 2,
            kv_heads: 1,
            is_sliding,
            attention_norm: norm,
            query: identity,
            key: identity,
            value: is_sliding.then_some(identity),
            query_norm: norm,
            key_norm: norm,
            attention_output: identity,
            post_attention_norm: norm,
            feed_forward_norm: norm,
            gate: zero,
            up: zero,
            down: zero,
            post_feed_forward_norm: norm,
            output_scale: None,
        })
        .collect();
    Ok((
        path,
        Gemma4Config {
            context_length: 5,
            embedding_length: 2,
            feed_forward_length: 2,
            query_heads: 1,
            sliding_window: 3,
            rms_epsilon: EPSILON,
            global_rope_base: 1_000_000.0,
            sliding_rope_base: 10_000.0,
            logit_softcap: SOFTCAP,
            vocab_size: 3,
            embeddings,
            output: embeddings,
            output_norm: norm,
            rope_factors,
            layers,
        },
    ))
}

fn normalize([a, b]: [f32; 2]) -> [f32; 2] {
    let rms = ((a * a + b * b) / 2.0 + EPSILON).sqrt();
    [a / rms, b / rms]
}

fn rotate([a, b]: [f32; 2], position: usize) -> [f32; 2] {
    let (sine, cosine) = (position as f32).sin_cos();
    [a * cosine - b * sine, b * cosine + a * sine]
}

fn round_half(vector: [f32; 2]) -> [f32; 2] {
    vector.map(|value| f16::from_f32(value).to_f32())
}

fn reference_logits() -> [f32; 3] {
    let mut rows = TOKENS.map(|id| EMBEDDINGS[id as usize].map(|value| value * 2.0_f32.sqrt()));
    for window in [3, TOKENS.len()] {
        let projected = rows.map(|row| normalize(normalize(row)));
        let values = projected.map(round_half);
        let queries: Vec<_> = projected
            .into_iter()
            .enumerate()
            .map(|(position, row)| rotate(row, position))
            .collect();
        let keys: Vec<_> = queries.iter().copied().map(round_half).collect();
        for (position, row) in rows.iter_mut().enumerate() {
            let mut weighted = [0.0; 2];
            let mut total = 0.0;
            for index in (position + 1).saturating_sub(window)..=position {
                let q = queries[position];
                let k = keys[index];
                let probability = (q[0] * k[0] + q[1] * k[1]).exp();
                total += probability;
                for (acc, value) in weighted.iter_mut().zip(values[index]) {
                    *acc += probability * value;
                }
            }
            for (value, delta) in row
                .iter_mut()
                .zip(normalize(weighted.map(|value| value / total)))
            {
                *value += delta;
            }
        }
    }
    let [a, b] = normalize(rows[rows.len() - 1]);
    EMBEDDINGS.map(|[x, y]| SOFTCAP * ((a * x + b * y) / SOFTCAP).tanh())
}

/// Match a CPU reference when a chunk crosses the sliding-window boundary,
/// with a subsequent global layer that uses K for the V projection.
#[test]
#[ignore = "requires Tesla M40 hardware"]
fn test_gemma4_chunk_keeps_rest_of_sliding_window() -> Result<()> {
    let (weights, config) = create_model()?;
    let context = CudaContext::new_m40()?;
    let props = context.current_device_props()?;
    ensure!(
        (props.major, props.minor) == (5, 2),
        "this test requires sm_52"
    );
    let mut session = Gemma4Session::load(context, &weights.0, 0, &config, TOKENS.len())?;
    let mut logits = [0.0; 3];
    session.forward(&TOKENS[..2], None)?;
    session.forward(&TOKENS[2..], Some(&mut logits))?;
    for (actual, expected) in logits.into_iter().zip(reference_logits()) {
        assert!(
            (actual - expected).abs() < 0.002,
            "actual {actual}, expected {expected}"
        );
    }
    Ok(())
}
