#![cfg(not(feature = "cuda"))]

use anyhow::Result;
use half::f16;
use m40_llm::decode::{decode_loop_with, greedy_sampler, StoppingCriteria};
use m40_llm::infer::LoadedModel;
use m40_llm::tokenizer::Tokenizer;
use std::ffi::c_void;

#[path = "common/tiny_gguf.rs"]
mod tiny_gguf;

#[test]
fn e2e_decode_tokens_cpu_identity() -> Result<()> {
    let (gguf, bytes) = tiny_gguf::make_identity_tiny_gguf(tiny_gguf::TinyGgufConfig::default());

    let model = LoadedModel::from_gguf(gguf, bytes, 0)?;
    let tokenizer = Tokenizer::byte_level();

    let eos_id = tokenizer.eos_id();
    let stopping = StoppingCriteria::new(Some(4), eos_id);
    let sampler = greedy_sampler(1234);

    // logits_fn: host path
    let logits_fn = {
        move |ids: &[u32]| -> anyhow::Result<Vec<f32>> {
            let tok_id = *ids.last().ok_or_else(|| anyhow::anyhow!("empty ids"))? as usize;
            let logits = unsafe {
                // Build hidden from embedding row (F16->F32) and compute logits via lm_head
                let tok = model
                    .device_tensors
                    .get("tok_embeddings.weight")
                    .ok_or_else(|| anyhow::anyhow!("missing tok_embeddings.weight"))?;
                let d_model = tok.shape[1] as usize;
                let row_bytes = d_model * 2;
                let off = tok.byte_offset as usize + tok_id * row_bytes;
                let row = &model.host_weights[off..off + row_bytes];
                let mut hidden = vec![0f32; d_model];
                for i in 0..d_model {
                    let lo = row[2 * i] as u16;
                    let hi = row[2 * i + 1] as u16;
                    hidden[i] = f16::from_bits(lo | (hi << 8)).to_f32();
                }
                model.logits_from_hidden(hidden.as_ptr() as *const c_void)?
            };
            Ok(logits)
        }
    };

    let ids = decode_loop_with(&tokenizer, "A", true, sampler, &stopping, logits_fn)?;
    // ids includes BOS (optional) and prompt, then generated tokens.
    // For identity setup, greedy repeats the last prompt token (byte for 'A' = 65)
    let last_prompt = *ids.get(ids.len() - 1 - 4).unwrap(); // token before 4 generated
    assert_eq!(last_prompt, 'A' as u32);
    for t in ids[ids.len() - 4..].iter() {
        assert_eq!(*t, last_prompt);
    }
    Ok(())
}

#[test]
fn legacy_tied_logits_read_the_supplied_host_vector() -> Result<()> {
    let cfg = tiny_gguf::TinyGgufConfig {
        vocab: 128,
        d_model: 32,
        ..Default::default()
    };
    let (mut gguf, bytes) = tiny_gguf::make_identity_tiny_gguf(cfg.clone());
    gguf.tensors.retain(|t| t.name != "output.weight");
    let model = LoadedModel::from_gguf(gguf, bytes, -1)?;
    let mut hidden = vec![0.0f32; cfg.d_model];
    hidden[17] = -2.0;
    hidden[23] = 3.0;
    let logits = unsafe { model.logits_from_hidden(hidden.as_ptr().cast())? };
    hidden.resize(cfg.vocab, 0.0);
    assert_eq!(logits, hidden);
    Ok(())
}

#[test]
fn invalid_dedicated_head_cannot_fall_back_to_compatible_embeddings() -> Result<()> {
    use m40_llm::gguf::GgmlDType;
    let cfg = tiny_gguf::TinyGgufConfig {
        vocab: 128,
        d_model: 32,
        ..Default::default()
    };
    let (mut gguf, bytes) = tiny_gguf::make_identity_tiny_gguf(cfg.clone());
    let embeddings = gguf
        .tensors
        .iter_mut()
        .find(|t| t.name == "tok_embeddings.weight")
        .unwrap();
    embeddings.shape.swap(0, 1);
    let hidden = vec![1.0f32; cfg.vocab];
    let mut model = LoadedModel::from_gguf(gguf, bytes, -1)?;
    let mut head = model.device_tensors.remove("output.weight").unwrap();
    assert!(model.map_lm_head()?.4);
    for alias in ["output.weight", "lm_head.weight", "output"] {
        head.dtype = GgmlDType::F32;
        model.device_tensors.insert(alias.into(), head.clone());
        let error = unsafe { model.logits_from_hidden(hidden.as_ptr().cast()) }.unwrap_err();
        assert!(error.to_string().contains("F32"), "{error}");
        let mut malformed = model.device_tensors.remove(alias).unwrap();
        malformed.dtype = GgmlDType::F16;
        malformed.shape.swap(0, 1);
        model.device_tensors.insert(alias.into(), malformed);
        let error = unsafe { model.logits_from_hidden(hidden.as_ptr().cast()) }.unwrap_err();
        assert!(error.to_string().contains("shape"), "{error}");
        model.device_tensors.remove(alias);
    }
    Ok(())
}

#[test]
fn native_embedding_orientation_uses_model_width_on_host() -> Result<()> {
    use m40_llm::generate::{generate_text, GenerateOptions, PromptFormat};
    use m40_llm::kv_compression::KvCompressionConfig;
    let cfg = tiny_gguf::TinyGgufConfig {
        vocab: 128,
        d_model: 96,
        ..Default::default()
    };
    let (gguf, bytes) = tiny_gguf::make_tied_identity_tiny_gguf(cfg);
    let model = LoadedModel::from_gguf(gguf, bytes, -1)?;
    let result = generate_text(
        &model,
        GenerateOptions {
            prompt: "A".into(),
            prompt_format: PromptFormat::Raw,
            max_tokens: Some(2),
            top_k: Some(1),
            seed: Some(0),
            kv_compression: KvCompressionConfig::dense_reference(),
            ..Default::default()
        },
    )?;
    assert_eq!(&result.token_ids[result.prompt_token_len..], &[65, 65]);
    Ok(())
}
