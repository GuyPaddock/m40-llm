#![cfg(all(feature = "cuda", nvcc))]

mod cuda_env;

use anyhow::Result;
use half::f16;
use m40_llm::gguf::{GgmlDType, GgufModel, GgufScalar, GgufTensor, GgufValue};
use m40_llm::infer::LoadedModel;
use std::collections::HashMap;
use std::ffi::c_void;

fn metadata(vocab: usize, d_model: usize) -> HashMap<String, GgufValue> {
    use GgufScalar as S;
    let mut m = HashMap::new();
    m.insert(
        "general.architecture".into(),
        GgufValue::Scalar(S::Str("llama".into())),
    );
    m.insert(
        "llama.embedding_length".into(),
        GgufValue::Scalar(S::U32(d_model as u32)),
    );
    m.insert(
        "llama.attention.head_count".into(),
        GgufValue::Scalar(S::U32(1)),
    );
    m.insert("llama.block_count".into(), GgufValue::Scalar(S::U32(1)));
    m.insert("llama.context_length".into(), GgufValue::Scalar(S::U32(16)));
    m.insert(
        "llama.feed_forward_length".into(),
        GgufValue::Scalar(S::U32((d_model * 2) as u32)),
    );
    m.insert(
        "llama.vocab_size".into(),
        GgufValue::Scalar(S::U32(vocab as u32)),
    );
    m
}

fn model_with_embeddings(dtype: GgmlDType, vocab: usize, d_model: usize) -> GgufModel {
    model_with_embedding_shape(dtype, vocab, d_model, vec![vocab as u64, d_model as u64])
}

fn model_with_embedding_shape(
    dtype: GgmlDType,
    vocab: usize,
    d_model: usize,
    shape: Vec<u64>,
) -> GgufModel {
    let mut gguf = GgufModel::new(0);
    gguf.metadata = metadata(vocab, d_model);
    gguf.tensors.push(GgufTensor {
        name: "tok_embeddings.weight".into(),
        dtype,
        shape,
        offset: 0,
    });
    gguf
}

fn read_device_f32(model: &LoadedModel, ptr: *const c_void, len: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; len * std::mem::size_of::<f32>()];
    unsafe {
        model
            .cuda
            .memcpy_d2h(bytes.as_mut_ptr() as *mut c_void, ptr, bytes.len())?;
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-3,
            "mismatch at {idx}: actual={a} expected={e}"
        );
    }
}

#[test]
fn f16_embedding_row_load_matches_host() -> Result<()> {
    let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
        return Ok(());
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }

    let vocab = 3;
    let d_model = 8;
    let token_id = 1u64;
    let values: Vec<f32> = (0..vocab * d_model)
        .map(|i| (i as f32 - 7.0) * 0.125)
        .collect();
    let mut weights = Vec::with_capacity(values.len() * 2);
    for &value in &values {
        weights.extend_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
    }

    let model = LoadedModel::from_gguf(
        model_with_embeddings(GgmlDType::F16, vocab, d_model),
        weights,
        -1,
    )?;
    let out = model
        .cuda
        .device_malloc(d_model * std::mem::size_of::<f32>())?;
    unsafe {
        model.load_token_embedding_to_f32(token_id, out)?;
    }
    let actual = read_device_f32(&model, out as *const c_void, d_model)?;
    unsafe {
        model.cuda.device_free(out)?;
    }

    let expected: Vec<f32> = values[token_id as usize * d_model..(token_id as usize + 1) * d_model]
        .iter()
        .map(|&v| f16::from_f32(v).to_f32())
        .collect();
    assert_close(&actual, &expected);
    Ok(())
}

#[test]
fn f16_embedding_column_load_matches_host() -> Result<()> {
    let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
        return Ok(());
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }

    let vocab = 5;
    let d_model = 4;
    let token_id = 3u64;
    let values: Vec<f32> = (0..d_model * vocab)
        .map(|i| (i as f32 - 5.0) * 0.25)
        .collect();
    let mut weights = Vec::with_capacity(values.len() * 2);
    for &value in &values {
        weights.extend_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
    }

    let model = LoadedModel::from_gguf(
        model_with_embedding_shape(
            GgmlDType::F16,
            vocab,
            d_model,
            vec![d_model as u64, vocab as u64],
        ),
        weights,
        -1,
    )?;
    let out = model
        .cuda
        .device_malloc(d_model * std::mem::size_of::<f32>())?;
    unsafe {
        model.load_token_embedding_to_f32(token_id, out)?;
    }
    let actual = read_device_f32(&model, out as *const c_void, d_model)?;
    unsafe {
        model.cuda.device_free(out)?;
    }

    let expected: Vec<f32> = values[token_id as usize * d_model..(token_id as usize + 1) * d_model]
        .iter()
        .map(|&value| f16::from_f32(value).to_f32())
        .collect();
    assert_close(&actual, &expected);
    Ok(())
}

#[test]
fn q80_embedding_row_load_matches_host() -> Result<()> {
    let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
        return Ok(());
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }

    let vocab = 3;
    let d_model = 64;
    let token_id = 1u64;
    let blocks_per_row = d_model / 32;
    let mut weights = Vec::with_capacity(vocab * blocks_per_row * 34);
    let mut expected_rows = vec![vec![0f32; d_model]; vocab];

    for (row, expected) in expected_rows.iter_mut().enumerate() {
        for block in 0..blocks_per_row {
            let scale = f16::from_f32(0.25 + row as f32 * 0.125 + block as f32 * 0.0625);
            weights.extend_from_slice(&scale.to_bits().to_le_bytes());
            for idx in 0..32 {
                let q = ((row as i32 * 17 + block as i32 * 5 + idx as i32) % 23 - 11) as i8;
                weights.push(q as u8);
                expected[block * 32 + idx] = scale.to_f32() * q as f32;
            }
        }
    }

    let model = LoadedModel::from_gguf(
        model_with_embeddings(GgmlDType::Q8_0, vocab, d_model),
        weights,
        -1,
    )?;
    let out = model
        .cuda
        .device_malloc(d_model * std::mem::size_of::<f32>())?;
    unsafe {
        model.load_token_embedding_to_f32(token_id, out)?;
    }
    let actual = read_device_f32(&model, out as *const c_void, d_model)?;
    unsafe {
        model.cuda.device_free(out)?;
    }

    assert_close(&actual, &expected_rows[token_id as usize]);
    Ok(())
}

#[test]
fn mapped_q8_projection_checks_pointer_identity_before_launch() -> Result<()> {
    use m40_llm::cuda::{CudaStream, DeviceBuffer};
    let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
        return Ok(());
    };
    cuda_env::require_sm52(&ctx)?;
    let gguf = model_with_embedding_shape(GgmlDType::Q8_0, 3, 32, vec![32, 3]);
    let mut weights = Vec::new();
    for scale in [0.5f32, 0.0, -1.0] {
        weights.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        weights.extend_from_slice(&[2; 32]);
    }
    let mut model = LoadedModel::from_gguf(gguf, weights, -1)?;
    let mut alias = model.device_tensors["tok_embeddings.weight"].clone();
    let input = DeviceBuffer::new_tagged(&model.cuda, 32 * 4, "test:input")?;
    let output = DeviceBuffer::new_tagged(&model.cuda, 3 * 4, "test:output")?;
    let (a, b, c) = (input.as_ptr(), alias.dptr, output.as_mut_ptr());
    unsafe {
        model
            .cuda
            .memcpy_h2d(input.as_mut_ptr(), [1.0f32; 32].as_ptr().cast(), 32 * 4)?;
        model.matmul_f32xf16_gguf_f32(a, b, c, 1, 3, 32)?;
        assert_eq!(read_device_f32(&model, c, 3)?, [32.0, 0.0, -64.0]);
        let err = model
            .matmul_f32xf16_gguf_f32_async(a, b, c, 1, 2, 32)
            .unwrap_err();
        assert!(err.to_string().contains("projection shape"), "{err:#}");
        alias.dtype = GgmlDType::F16;
        model.device_tensors.insert("bad_alias".to_owned(), alias);
        let err = model
            .matmul_f32xf16_gguf_f32_async(a, b, c, 1, 3, 32)
            .unwrap_err();
        assert!(err.to_string().contains("ambiguous"), "{err:#}");
        model.device_tensors.remove("bad_alias");
        model
            .cuda
            .memcpy_h2d(input.as_mut_ptr(), [-0.5f32; 32].as_ptr().cast(), 32 * 4)?;
        model.matmul_f32xf16_gguf_f32_async(a, b, c, 1, 3, 32)?;
        model.cuda.synchronize_stream(CudaStream::Prefill)?;
        assert_eq!(read_device_f32(&model, c, 3)?, [-16.0, 0.0, 32.0]);
    }
    Ok(())
}
