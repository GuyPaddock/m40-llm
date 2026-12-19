#![cfg(all(feature = "cuda", nvcc))]

// FP64 fixture adapted from
// 86e15affca6975a44689156cb584f2ff8918e9d1.
#[path = "common/cuda_test_scope.rs"]
mod cuda_test_scope;
#[path = "common/env_restore.rs"]
mod env_restore;

use anyhow::{ensure, Result};
use env_restore::EnvRestore;
use half::f16;
use m40_llm::cuda::{CudaContext, CudaStream, DeviceBuffer, KVCache};

const Q_HEADS: u32 = 16;
const KV_HEADS: usize = 2;
const DIM: usize = 128;

fn rotate_absolute(values: &mut [f32], position: usize) {
    for head in values.chunks_exact_mut(DIM) {
        for d in 0..DIM / 2 {
            let angle = position as f64 / 1_000_000_f64.powf((2 * d) as f64 / DIM as f64);
            let (sin, cos) = angle.sin_cos();
            let a = head[d] as f64;
            let b = head[d + DIM / 2] as f64;
            head[d] = (a * cos - b * sin) as f32;
            head[d + DIM / 2] = (a * sin + b * cos) as f32;
        }
    }
}

struct Fixture {
    ctx: CudaContext,
    kv: KVCache,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    q: DeviceBuffer,
    output: DeviceBuffer,
}

impl Fixture {
    fn new(valid_tokens: usize) -> Result<Self> {
        let ctx = CudaContext::new(-1)?;
        let props = ctx.current_device_props()?;
        ensure!(
            props.major == 5 && props.minor == 2,
            "head128 tests require an M40"
        );
        let kv = KVCache::new_with_context(
            &ctx,
            valid_tokens as u32 + 3,
            3,
            KV_HEADS as u32,
            DIM as u32,
        )?;
        let k_device = DeviceBuffer::new_tagged(&ctx, KV_HEADS * DIM * 4, "head128_test:k")?;
        let v_device = DeviceBuffer::new_tagged(&ctx, KV_HEADS * DIM * 4, "head128_test:v")?;
        let mut keys = vec![Vec::new(); 3];
        let mut values = vec![Vec::new(); 3];
        for slot in [0, 2] {
            for token in 0..=valid_tokens {
                let mut k: Vec<f32> = (0..KV_HEADS * DIM)
                    .map(|d| ((token * 17 + d * 13 + slot * 19) % 257) as f32 / 128.0 - 1.0)
                    .collect();
                let mut v: Vec<f32> = (0..KV_HEADS * DIM)
                    .map(|d| ((token * 31 + d * 7 + slot * 43) % 251) as f32 / 125.0 - 1.0)
                    .collect();
                rotate_absolute(&mut k, token + 17);
                if token == valid_tokens {
                    k.fill(f32::NAN);
                    v.fill(f32::NAN);
                } else {
                    keys[slot].extend(k.iter().map(|&x| f16::from_f32(x).to_f32()));
                    values[slot].extend(v.iter().map(|&x| f16::from_f32(x).to_f32()));
                }
                unsafe {
                    ctx.memcpy_h2d(k_device.as_mut_ptr(), k.as_ptr().cast(), KV_HEADS * DIM * 4)?;
                    ctx.memcpy_h2d(v_device.as_mut_ptr(), v.as_ptr().cast(), KV_HEADS * DIM * 4)?;
                    kv.append_token_f32(&ctx, slot as u32, k_device.as_ptr(), v_device.as_ptr())?;
                }
            }
        }
        ctx.synchronize_stream(CudaStream::Decode)?;
        for slot in [0, 2] {
            assert_eq!(
                kv.debug_sequence_length(&ctx, slot)?,
                valid_tokens as u32 + 1
            );
        }
        assert_eq!(kv.debug_sequence_length(&ctx, 1)?, 0);
        let q = DeviceBuffer::new_tagged(&ctx, Q_HEADS as usize * DIM * 4, "head128_test:q")?;
        let output = DeviceBuffer::new_tagged(&ctx, q.bytes(), "head128_test:output")?;
        Ok(Self {
            ctx,
            kv,
            keys,
            values,
            q,
            output,
        })
    }

    fn upload_query(&self, seq_len: usize, scale: f32) -> Result<Vec<f32>> {
        let mut query: Vec<f32> = (0..Q_HEADS as usize * DIM)
            .map(|d| (((d * 23 + 5) % 257) as f32 / 128.0 - 1.0) * scale)
            .collect();
        rotate_absolute(&mut query, seq_len + 16);
        unsafe {
            self.ctx
                .memcpy_h2d(self.q.as_mut_ptr(), query.as_ptr().cast(), self.q.bytes())?;
        }
        Ok(query)
    }

    fn read(&self, buffer: &DeviceBuffer) -> Result<Vec<f32>> {
        let mut output = vec![0.0; Q_HEADS as usize * DIM];
        unsafe {
            self.ctx
                .memcpy_d2h(output.as_mut_ptr().cast(), buffer.as_ptr(), buffer.bytes())?;
        }
        Ok(output)
    }

    fn cpu_attention(&self, slot: usize, seq_len: usize, query: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; query.len()];
        for head in 0..Q_HEADS as usize {
            let kv_head = head / (Q_HEADS as usize / KV_HEADS);
            let mut scores: Vec<f64> = (0..seq_len)
                .map(|token| {
                    let base = token * KV_HEADS * DIM + kv_head * DIM;
                    (0..DIM)
                        .map(|d| query[head * DIM + d] as f64 * self.keys[slot][base + d] as f64)
                        .sum::<f64>()
                        / (DIM as f64).sqrt()
                })
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in &mut scores {
                *score = (*score - maximum).exp();
            }
            let sum: f64 = scores.iter().sum();
            for d in 0..DIM {
                let weighted_sum = scores
                    .iter()
                    .enumerate()
                    .map(|(token, &weight)| {
                        weight
                            * self.values[slot][token * KV_HEADS * DIM + kv_head * DIM + d] as f64
                    })
                    .sum::<f64>();
                output[head * DIM + d] = (weighted_sum / sum) as f32;
            }
        }
        output
    }
}

fn check_close(actual: &[f32], expected: &[f32], label: &str) -> (f32, f64) {
    assert_eq!(actual.len(), expected.len());
    let mut maximum = 0.0_f32;
    let mut total = 0.0_f64;
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= 1e-3 + 1e-4 * b.abs(),
            "{label} element {index}: actual={a} expected={b}"
        );
        maximum = maximum.max((a - b).abs());
        total += f64::from((a - b).abs());
    }
    (maximum, total / actual.len() as f64)
}

#[test]
#[ignore = "serial M40 FP64 and exact ordinary comparison"]
fn extended_head128_matches_scalar_and_reference() -> Result<()> {
    let _lock = cuda_test_scope::lock_cuda();
    let initial_bytes = CudaContext::total_device_bytes();
    let fixture = Fixture::new(8449)?;
    for length in [8191, 8192, 8193, 8197, 8448, 8449] {
        let query = fixture.upload_query(length, 2.0)?;
        let reference = fixture.cpu_attention(2, length, &query);
        let run = |policy| -> Result<Vec<u32>> {
            let _policy = EnvRestore::set("M40LLM_LONG_CONTEXT_ATTENTION", policy);
            let sentinel = vec![f32::NAN; query.len()];
            // Poison the full result between calls to detect a skipped dispatch.
            unsafe {
                fixture.ctx.memcpy_h2d(
                    fixture.output.as_mut_ptr(),
                    sentinel.as_ptr().cast(),
                    fixture.output.bytes(),
                )?;
                fixture.kv.attention_last_token_f32_gqa_async(
                    &fixture.ctx,
                    2,
                    fixture.q.as_ptr(),
                    Q_HEADS,
                    length as u32,
                    fixture.output.as_mut_ptr(),
                )?;
            }
            fixture.ctx.synchronize_stream(CudaStream::Decode)?;
            let actual = fixture.read(&fixture.output)?;
            let (max_error, mean_error) = check_close(&actual, &reference, "head128");
            eprintln!(
                "{}",
                serde_json::json!({"kind":"reference","length":length,
                "policy":policy,"max_abs_error":max_error,"mean_abs_error":mean_error})
            );
            Ok(actual.into_iter().map(f32::to_bits).collect())
        };
        let ordinary = run("0")?;
        let candidate = run("1")?;
        for (index, (&a, &b)) in ordinary.iter().zip(&candidate).enumerate() {
            assert_eq!(a, b, "length={length} index={index}");
        }
    }
    drop(fixture);
    assert_eq!(CudaContext::total_device_bytes(), initial_bytes);
    Ok(())
}
