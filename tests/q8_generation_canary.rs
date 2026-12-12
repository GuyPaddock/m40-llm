#![cfg(all(feature = "cuda", nvcc))]

mod cuda_env;

use anyhow::{Context, Result};
use m40_llm::cuda::CudaContext;
use m40_llm::generate::{generate_text, GenerateOptions, PromptFormat};
use m40_llm::gguf::{self, GgmlDType};
use m40_llm::infer::LoadedModel;
use m40_llm::kv_compression::{KvCompressMode, KvCompressionConfig, ScopedRuntimeConfig};
use m40_llm::profile;
use std::path::PathBuf;

// One process and a single test keep launch counters and trace settings isolated.
#[test]
#[ignore = "requires M40LLM_Q8_GENERATION_MODEL and the pinned Qwen2.5-3B Q8_0 checkpoint"]
fn q8_0_real_model_generation_canary() -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os("M40LLM_Q8_GENERATION_MODEL")
            .context("set M40LLM_Q8_GENERATION_MODEL to the verified Qwen GGUF")?,
    );
    let ctx = cuda_env::ctx_m40_or_skip().context("Qwen canary requires an M40")?;
    cuda_env::require_sm52(&ctx)?;
    drop(ctx);
    let before = CudaContext::total_device_bytes();
    let gguf = gguf::load_gguf(&path)?;
    let mut model = LoadedModel::from_gguf(gguf, std::fs::read(&path)?, -1)?;
    verify_prompt_cohorts(&model)?;
    let cfg = &model.model_config;
    assert_eq!(cfg.architecture, "qwen2");
    assert_eq!(cfg.block_count, 36);
    assert_eq!(
        (cfg.embedding_length, cfg.feed_forward_length),
        (2048, 11008)
    );
    assert_eq!(
        (
            cfg.attention_head_count,
            cfg.attention_head_count_kv,
            cfg.attention_key_length
        ),
        (16, 2, 128)
    );
    let vocab = cfg.vocab_size as usize;
    for layer in 0..36 {
        let weights = model.map_standard_layer(layer)?;
        for tensor in [
            &weights.wq,
            &weights.wk,
            &weights.wv,
            &weights.wo,
            &weights.w_gate,
            &weights.w_up,
            &weights.w_down,
        ] {
            assert_eq!(tensor.dtype, GgmlDType::Q8_0, "layer {layer}");
        }
    }
    let (name, head, _, n, tied) = model.map_lm_head()?;
    assert!(tied);
    assert_eq!(head.dtype, GgmlDType::Q8_0);
    assert_eq!(n, vocab);
    eprintln!(
        "model={} weights={} head={name} vocab={vocab} projections=252",
        path.display(),
        model.weights_len
    );

    std::env::set_var("M40LLM_KV_LOGIT_TRACE", "1");
    for config in [
        KvCompressionConfig::dense_reference(),
        KvCompressionConfig::default(),
    ] {
        let _runtime = ScopedRuntimeConfig::new(config.clone());
        if config.mode == KvCompressMode::Off {
            model.allocate_kv_cache_for_layers(2048)?;
        } else {
            model.allocate_compressed_kv_cache_for_layers(2048, &config)?;
        }
        assert_eq!(model.validate_full_layer_decode()?, (2048, 11008));
        let mut reference = None;
        for repeat in 0..2 {
            profile::reset();
            let result = generate_text(
                &model,
                GenerateOptions {
                    prompt: "What is 2+2? Answer with one digit.".to_owned(),
                    max_tokens: Some(8),
                    top_k: Some(1),
                    temperature: None,
                    seed: Some(0),
                    log_prefix: "q8_generation_canary",
                    kv_compression: config.clone(),
                    prompt_format: PromptFormat::Auto,
                    reset_kv_cache: true,
                    ..Default::default()
                },
            )?;
            let launches: u64 = profile::snapshot()
                .by_op
                .iter()
                .filter(|(op, _)| **op == "gemm_f32xq8_0_gguf_f32")
                .map(|(_, counts)| counts.launches)
                .sum();
            let trace = result
                .generated_logit_trace
                .context("missing full-logit trace")?;
            eprintln!("repeat={repeat} mode={:?} cache_bytes={:?} tracked_bytes={} launches={launches} prompt_tokens={} ids={:?} output={:?}",
                config.mode, result.final_kv_allocated_bytes, CudaContext::total_device_bytes(),
                result.prompt_token_len, result.token_ids, result.output);
            assert_eq!(result.output.trim(), "4");
            assert!(result.final_kv_allocated_bytes.is_some_and(|n| n > 0));
            assert!(!trace.is_empty());
            assert_eq!(
                trace.len() + result.prompt_token_len,
                result.token_ids.len()
            );
            assert!(
                launches >= 253 * trace.len() as u64,
                "only {launches} Q8 launches"
            );
            for (step, row) in trace.iter().enumerate() {
                assert_eq!(row.step, step);
                assert_eq!(row.logits.len(), vocab);
                assert!(row.logits.iter().all(|x| x.is_finite()));
                assert_eq!(
                    row.sampled_token_id,
                    result.token_ids[result.prompt_token_len + step]
                );
                let chosen = row.logits[row.sampled_token_id as usize];
                assert!(row.logits.iter().all(|&x| x <= chosen));
            }
            let bits: Vec<u32> = trace
                .iter()
                .flat_map(|row| row.logits.iter().map(|x| x.to_bits()))
                .collect();
            let observed = (result.token_ids, bits);
            if let Some(first) = &reference {
                assert!(&observed == first, "repeated IDs or full logits changed");
            } else {
                reference = Some(observed);
            }
        }
    }
    drop(model);
    assert_eq!(CudaContext::total_device_bytes(), before);
    Ok(())
}

/// Check every ID in the original November requests, including the middle of
/// long prompts, without changing prompt preparation in the runtime.
fn verify_prompt_cohorts(model: &LoadedModel) -> Result<()> {
    use m40_llm::generate::prepare_prompt;
    use m40_llm::tokenizer::Tokenizer;
    let Some(manifest) = std::env::var_os("M40LLM_Q8_PROMPT_MANIFEST") else {
        return Ok(());
    };
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
    let cases = manifest["cases"]
        .as_array()
        .context("missing prompt cases")?;
    assert_eq!(cases.len(), 3);
    let tokenizer = Tokenizer::from_gguf_metadata(&model.gguf.metadata)?;
    let bos = tokenizer.bos_id().context("expected Qwen BOS")?;
    for (case, count) in cases.iter().zip([65, 2060, 8197]) {
        let raw = case["request"]["prompt"]
            .as_str()
            .context("missing prompt")?;
        let expected: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone())?;
        assert_eq!(expected.len(), count);
        let historical = tokenizer.encode_with_specials(raw, false, false)?;
        assert_eq!(historical, expected);
        let (prompt, add_bos) = prepare_prompt(&tokenizer, raw, PromptFormat::Raw);
        let actual = tokenizer.encode_with_specials(&prompt, add_bos, false)?;
        assert_eq!(actual.len(), count + 1);
        assert_eq!(actual[0], bos);
        assert_eq!(actual[1..], historical);
        eprintln!(
            "case={} bos={bos} historical={} current={} suffix_exact=true",
            case["name"],
            count,
            actual.len()
        );
    }
    Ok(())
}
