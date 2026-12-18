#![cfg(all(feature = "cuda", nvcc))]

// Explicit historical inputs, separate from the normal CLI's extra BOS.
use anyhow::{ensure, Context, Result};
use m40_llm::cuda::{ffi_debug_read_kv_token, CudaContext};
use m40_llm::decode_session::DecodeSession;
use m40_llm::generate::{decode_generated_text, sampler_from_options, GenerateOptions};
use m40_llm::gguf;
use m40_llm::infer::LoadedModel;
use m40_llm::kv_compression::{KvCompressionConfig, ScopedRuntimeConfig};
use m40_llm::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

fn digest(write_bytes: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<String> {
    let mut hash = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input =
        BufWriter::with_capacity(1 << 20, hash.stdin.take().context("sha256sum stdin")?);
    let result = write_bytes(&mut input).and_then(|()| Ok(input.flush()?));
    drop(input);
    let output = hash.wait_with_output()?;
    result?;
    ensure!(output.status.success(), "sha256sum failed");
    Ok(String::from_utf8(output.stdout)?
        .split_whitespace()
        .next()
        .context("no SHA-256")?
        .to_owned())
}

fn logits_digest(rows: &[Vec<f32>]) -> Result<String> {
    digest(|sink| {
        for row in rows {
            for &value in row {
                sink.write_all(&value.to_le_bytes())?;
            }
        }
        Ok(())
    })
}

// Read all live keys and values in position, layer, K/V order. Prefix reads
// after generation exclude any later positions. Verify the live cursor too.
fn kv_digest(model: &LoadedModel, live: usize, prefix: usize) -> Result<String> {
    let cache = model.kv_cache.as_ref().context("missing dense cache")?;
    ensure!(prefix <= live && cache.elems_per_token() == 256);
    let slots = (0..36)
        .map(|layer| model.kv_cache_physical_slot_for_layer_sequence(layer, 0))
        .collect::<Result<Vec<_>>>()?;
    for &slot in &slots {
        assert_eq!(
            cache.debug_sequence_length(&model.cuda, slot)? as usize,
            live
        );
    }
    digest(|sink| {
        for pos in 0..prefix {
            for &slot in &slots {
                let mut k = [0_u16; 256];
                let mut v = [0_u16; 256];
                // All model work is synchronized by the logits readback.
                // Each buffer fits exactly one validated two-head FP16 row.
                unsafe {
                    ensure!(
                        ffi_debug_read_kv_token(
                            &model.cuda,
                            cache,
                            slot,
                            pos as u32,
                            k.as_mut_ptr().cast(),
                            v.as_mut_ptr().cast()
                        ) == 0,
                        "KV readback"
                    );
                }
                for &bits in k.iter().chain(&v) {
                    ensure!(bits & 0x7c00 != 0x7c00, "nonfinite KV");
                    sink.write_all(&bits.to_le_bytes())?;
                }
            }
        }
        Ok(())
    })
}

fn session(model: &LoadedModel) -> Result<DecodeSession> {
    model.reset_kv_cache()?;
    DecodeSession::new(model, 2048, true, "long", "long:x", "long:out")
}

fn check_logits(row: &[f32], vocab: usize) -> Result<()> {
    ensure!(
        row.len() == vocab && row.iter().all(|x| x.is_finite()),
        "invalid logits"
    );
    Ok(())
}

#[test]
#[ignore = "isolated historical Qwen dense request on the M40"]
fn qwen_dense_request() -> Result<()> {
    run_request(false)
}

/// Independent, untimed correctness oracle. Never include its elapsed time
/// in paired results or reinterpret the censored control as a completion.
#[test]
#[ignore = "full scalar Qwen long reference, approximately fourteen hours on M40"]
fn qwen_scalar_oracle() -> Result<()> {
    run_request(true)
}

fn run_request(oracle: bool) -> Result<()> {
    ensure!(!cfg!(debug_assertions));
    let case_name = std::env::var("M40LLM_RESEARCH_CASE")?;
    let policy = std::env::var("M40LLM_LONG_CONTEXT_ATTENTION")?;
    if oracle {
        ensure!(case_name == "long" && policy == "0");
    }
    ensure!(matches!(policy.as_str(), "0" | "1"));
    let checkpoint = std::path::PathBuf::from(std::env::var("M40LLM_Q8_GENERATION_MODEL")?);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(std::env::var("M40LLM_Q8_PROMPT_MANIFEST")?)?)?;
    let case = manifest["cases"]
        .as_array()
        .context("cases")?
        .iter()
        .find(|c| c["name"] == case_name)
        .context("missing request")?;
    let expected: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone())?;
    let prompt = case["request"]["prompt"].as_str().context("prompt")?;
    let budget = case["request"]["max_tokens"].as_u64().context("budget")? as usize;
    let capacity: u32 = serde_json::from_value(case["context"].clone())?;
    assert_eq!(
        (expected.len(), budget, capacity),
        match case_name.as_str() {
            "long" => (8197, 128, 8448),
            "medium" => (2060, 128, 2304),
            "short" => (65, 512, 1024),
            _ => anyhow::bail!("unknown request"),
        }
    );
    let initial = CudaContext::total_device_bytes();
    let _dense = ScopedRuntimeConfig::new(KvCompressionConfig::dense_reference());
    let loading = Instant::now();
    let mut model = LoadedModel::from_gguf(
        gguf::load_gguf(&checkpoint)?,
        std::fs::read(&checkpoint)?,
        -1,
    )?;
    model.allocate_kv_cache_for_layers(capacity)?;
    assert_eq!(model.validate_full_layer_decode()?, (2048, 11008));
    assert_eq!(model.model_config.block_count, 36);
    let vocab = model.model_config.vocab_size as usize;
    let tokenizer = Tokenizer::from_gguf_metadata(&model.gguf.metadata)?;
    let stops = tokenizer.stop_ids();
    assert_eq!(stops, [151643, 151645]);
    let loaded = loading.elapsed().as_secs_f64();
    // Warm the resident model without reusing any prompt state.
    let mut warm = session(&model)?;
    check_logits(&warm.logits_for_ids(&expected[..8], |_| {})?, vocab)?;
    drop(warm);
    eprintln!(
        "{}",
        json!({"kind":"admission","case":case_name,"policy":policy,"load_s":loaded,
        "weights":model.weights_len,"capacity":capacity,"kv":model.kv_cache.as_ref().unwrap().actual_bytes(),
        "tracked":CudaContext::total_device_bytes(),"vocab":vocab,"warm_positions":8})
    );

    let start = Instant::now();
    let mut ids = tokenizer.encode_with_specials(prompt, false, false)?;
    assert_eq!(ids, expected);
    let mut sampler = sampler_from_options(&GenerateOptions {
        top_k: Some(1),
        seed: Some(0),
        ..Default::default()
    })?;
    let mut decode = session(&model)?;
    let mut transition = None;
    let mut trace = Vec::with_capacity(budget);
    let mut arrivals = Vec::with_capacity(budget);
    let mut last_in_time = 0;
    let mut expired = false;
    let mut last_end = 0.0;
    // The first step over the limit drains normally. Only the separate
    // transition diagnostic may advance a timed-out prefix through 8193.
    let mut processed = 0;
    for length in 1..=expected.len() {
        let row = decode.logits_for_ids(&ids[..length], |_| {})?;
        let end = start.elapsed().as_secs_f64();
        check_logits(&row, vocab)?;
        processed = length;
        if oracle || end <= 3600.0 {
            last_in_time = length;
            last_end = end;
        } else if !expired {
            eprintln!(
                "{}",
                json!({"kind":"deadline","last_in_time":last_in_time,
                "last_end":last_end,"drained":length,"elapsed_s":end})
            );
            expired = true;
        }
        if length.is_multiple_of(256) || length >= 8191 || length == expected.len() {
            eprintln!(
                "{}",
                json!({"kind":"prefill","positions":length,"elapsed_s":end,"after_deadline":expired})
            );
        }
        if length == 8193 {
            transition = Some(row.clone());
        }
        if expired && length >= 8193.min(expected.len()) {
            break;
        }
        if length == expected.len() {
            trace.push(row);
        }
    }
    if !expired {
        for step in 0..budget {
            if step > 0 {
                let row = decode.logits_for_ids(&ids, |_| {})?;
                check_logits(&row, vocab)?;
                processed = ids.len();
                trace.push(row);
            }
            let next = sampler.sample(&trace[step])? as u32;
            let end = start.elapsed().as_secs_f64();
            if !oracle && end > 3600.0 {
                expired = true;
                break;
            }
            last_end = end;
            last_in_time = processed;
            ids.push(next);
            arrivals.push(end);
            if oracle {
                eprintln!(
                    "{}",
                    json!({"kind":"oracle_progress","step":step,"id":next})
                );
            }
            if stops.contains(&next) {
                break;
            }
        }
    }
    assert_eq!(decode.processed_len(), processed);
    drop(decode);
    let text = decode_generated_text(&tokenizer, &ids, expected.len())?;
    let elapsed = start.elapsed().as_secs_f64();
    expired |= !oracle && elapsed > 3600.0;
    let generated = &ids[expected.len()..];
    if !expired {
        ensure!(generated.len() == budget || generated.last().is_some_and(|id| stops.contains(id)));
        assert_eq!(trace.len(), generated.len());
        assert_eq!(processed + 1, ids.len());
    }
    eprintln!(
        "{}",
        json!({"kind":"outcome","case":case_name,"policy":policy,"oracle":oracle,"deadline_exceeded":expired,
        "last_in_time":last_in_time,"last_end":last_end,"elapsed_with_drain_s":elapsed,"processed":processed,
        "ids":generated,"text":text,"arrivals_s":arrivals,"tracked":CudaContext::total_device_bytes()})
    );
    if let Some(row) = transition {
        let token = sampler.sample_greedy(&row)?;
        eprintln!(
            "{}",
            json!({"kind":"transition","length":8193,"greedy":token,
            "logits":logits_digest(&[row])?,"valid_kv":kv_digest(&model,processed,8193)?})
        );
    }
    eprintln!(
        "{}",
        json!({"kind":"state","rows":trace.len(),"logits":logits_digest(&trace)?,
        "valid_kv":kv_digest(&model,processed,processed)?,"positions":processed})
    );
    drop(model);
    assert_eq!(CudaContext::total_device_bytes(), initial);
    Ok(())
}
