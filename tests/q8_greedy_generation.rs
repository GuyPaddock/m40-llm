#![cfg(all(feature = "cuda", nvcc))]

use anyhow::{Context, Result};
use m40_llm::cuda::CudaContext;
use m40_llm::generate::{generate_text, GenerateOptions};
use m40_llm::gguf;
use m40_llm::infer::LoadedModel;
use m40_llm::kv_compression::{KvCompressMode, KvCompressionConfig, ScopedRuntimeConfig};
use m40_llm::profile;
use std::path::PathBuf;

// One standalone process isolates the runtime flags and launch counters.
#[test]
#[ignore = "requires the pinned Qwen2.5-3B Q8_0 model on an isolated M40"]
fn greedy_readback_preserves_prompt_sampling_and_stop() -> Result<()> {
    let path =
        PathBuf::from(std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("set Qwen GGUF")?);
    let initial = CudaContext::total_device_bytes();
    let mut model = LoadedModel::from_gguf(gguf::load_gguf(&path)?, std::fs::read(&path)?, -1)?;
    for config in [
        KvCompressionConfig::dense_reference(),
        KvCompressionConfig::default(),
    ] {
        let _scope = ScopedRuntimeConfig::new(config.clone());
        if config.mode == KvCompressMode::Off {
            model.allocate_kv_cache_for_layers(2048)?;
        } else {
            model.allocate_compressed_kv_cache_for_layers(2048, &config)?;
        }
        let options = GenerateOptions {
            prompt: "What is 2+2? Answer with one digit.".into(),
            max_tokens: Some(8),
            top_k: Some(1),
            seed: Some(0),
            reset_kv_cache: true,
            kv_compression: config.clone(),
            ..Default::default()
        };
        let run = |options: GenerateOptions, enable: bool, trace: bool| -> Result<_> {
            std::env::set_var("M40LLM_CUDA_GREEDY_ARGMAX", if enable { "1" } else { "0" });
            std::env::set_var("M40LLM_KV_LOGIT_TRACE", if trace { "1" } else { "0" });
            profile::reset();
            let out = generate_text(&model, options)?;
            let ops = profile::snapshot().by_op;
            let launches = ops.get("q8_greedy_token").map_or(0, |o| o.launches);
            let joint = ops.get("q8_joint").map_or(0, |o| o.launches);
            if model.q8_execution.stats().pairs != 0 {
                let down = ops.get("q8_split_row").map_or(0, |o| o.launches);
                assert!(joint >= 36);
                assert_eq!(joint, down);
            } else {
                assert_eq!(joint, 0);
            }
            let d2h = ops.values().map(|o| o.d2h_bytes).sum::<u64>();
            assert_eq!(out.generated_logit_trace.is_some(), trace);
            eprintln!(
                "mode={:?} enable={enable} trace={trace} launches={launches} d2h={d2h} joint={joint} ids={:?}",
                config.mode, out.token_ids
            );
            Ok((out, launches, d2h))
        };
        let (host, host_count, host_bytes) = run(options.clone(), false, false)?;
        assert_eq!(host_count, 0);
        assert_eq!(&host.token_ids[host.prompt_token_len..], &[19, 151645]);
        let (device, count, bytes) = run(options.clone(), true, false)?;
        assert_eq!(device.token_ids, host.token_ids);
        assert_eq!(device.output, host.output);
        assert_eq!(device.prefill_mode, host.prefill_mode);
        assert_eq!(count, 1);
        assert_eq!(host_bytes - bytes, 151936 * 4 - 4);
        let (traced, count, _) = run(options.clone(), true, true)?;
        assert_eq!(count, 0);
        assert_eq!(traced.token_ids, host.token_ids);
        assert_eq!(traced.generated_logit_trace.unwrap().len(), 2);
        let sampled = GenerateOptions {
            top_k: Some(3),
            temperature: Some(0.7),
            max_tokens: Some(3),
            ..options
        };
        let (host, _, _) = run(sampled.clone(), false, false)?;
        let (device, count, _) = run(sampled, true, false)?;
        assert_eq!(count, 0);
        assert_eq!(host.token_ids, device.token_ids);
    }
    drop(model);
    assert_eq!(CudaContext::total_device_bytes(), initial);
    Ok(())
}
