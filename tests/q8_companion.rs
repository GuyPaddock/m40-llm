#![cfg(all(feature = "cuda", nvcc))]

// The buffered server does not return prompt and decode timings. Use
// generate_text with its normal raw template, capacity and cache here.
use anyhow::{ensure, Context, Result};
use m40_llm::cuda::CudaContext;
use m40_llm::generate::{generate_text, GenerateOptions, PromptFormat};
use m40_llm::gguf;
use m40_llm::infer::LoadedModel;
use m40_llm::kv_compression::{KvCompressionConfig, ScopedRuntimeConfig};
use m40_llm::profile;
use serde_json::{json, Value};
use std::path::PathBuf;

#[test]
#[ignore = "isolated Qwen serving companion on M40"]
fn q8_raw_companion() -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("pinned GGUF required")?,
    );
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(std::env::var("M40LLM_Q8_PROMPT_MANIFEST")?)?)?;
    let case = manifest["cases"]
        .as_array()
        .context("cases")?
        .iter()
        .find(|c| c["name"] == "short")
        .context("short")?;
    let prompt = case["request"]["prompt"].as_str().context("prompt")?;
    let mut expected = vec![151643u32];
    expected.extend(serde_json::from_value::<Vec<u32>>(
        case["prompt_ids"].clone(),
    )?);
    assert_eq!(expected.len(), 66);
    let before = CudaContext::total_device_bytes();
    let config = KvCompressionConfig::default();
    let _scope = ScopedRuntimeConfig::new(config.clone());
    let mut model = LoadedModel::from_gguf(gguf::load_gguf(&path)?, std::fs::read(&path)?, -1)?;
    let capacity = model.model_config.context_length;
    assert_eq!(capacity, 32768);
    model.allocate_compressed_kv_cache_for_layers(capacity, &config)?;
    let options = GenerateOptions {
        prompt: prompt.to_owned(),
        max_tokens: Some(512),
        seed: Some(0),
        top_k: Some(1),
        kv_compression: config,
        prompt_format: PromptFormat::Raw,
        reset_kv_cache: true,
        ..Default::default()
    };
    let warm = generate_text(
        &model,
        GenerateOptions {
            max_tokens: Some(2),
            ..options.clone()
        },
    )?;
    profile::reset();
    let out = generate_text(&model, options)?;
    ensure!(out.token_ids.starts_with(&warm.token_ids));
    assert_eq!(out.prompt_token_len, 66);
    assert_eq!(out.token_ids[..66], expected);
    assert_eq!(out.token_ids.len(), 578);
    assert_eq!(out.final_kv_allocated_bytes, Some(912010896));
    let stats = model.q8_execution.stats();
    let ops = profile::snapshot().by_op;
    let launches = |name| ops.get(name).map_or(0, |o| o.launches);
    let split = launches("q8_split_row");
    let greedy = launches("q8_greedy_token");
    ensure!(out.prefill_mode == "sequential-kv-compressed");
    assert_eq!(split, stats.tensors as u64 * 577);
    assert_eq!(
        greedy,
        if std::env::var("M40LLM_CUDA_GREEDY_ARGMAX")? == "1" {
            511
        } else {
            0
        }
    );
    eprintln!(
        "{}",
        json!({"kind":"companion","stats":stats,"prefill_ms":out.prompt_prefill_elapsed_ms,
        "decode_ms":out.generated_decode_elapsed_ms,"total_ms":out.total_elapsed_ms,
        "prompt":expected,"ids":&out.token_ids[66..],"greedy":greedy,"split":split,"kv":out.final_kv_allocated_bytes,
        "d2h":ops.values().map(|o|o.d2h_bytes).sum::<u64>()})
    );
    drop(model);
    assert_eq!(CudaContext::total_device_bytes(), before);
    Ok(())
}
