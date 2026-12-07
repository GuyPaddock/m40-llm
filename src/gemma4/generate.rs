use std::path::Path;

use anyhow::{ensure, Result};

use super::{Gemma4Config, Gemma4Tokenizer};
use crate::cuda::gemma4::{Gemma4Session, PREFILL_ROWS};
use crate::cuda::CudaContext;
use crate::generate::{sampler_from_options, GenerateOptions, PromptFormat};
use crate::gguf::GgufModel;

const MAX_CONTEXT_TOKENS: usize = 32_768;

/// Generate text with the dense Gemma 4 12B CUDA path.
pub fn generate_gemma4_text(
    path: &Path,
    model: &GgufModel,
    context: CudaContext,
    max_context_tokens: Option<usize>,
    options: &GenerateOptions,
) -> Result<String> {
    let config = Gemma4Config::from_gguf(model, path.metadata()?.len())?;
    let tokenizer = Gemma4Tokenizer::from_metadata(&model.metadata)?;
    ensure!(
        matches!(
            options.prompt_format,
            PromptFormat::Auto | PromptFormat::Raw
        ),
        "Gemma 4 supports --prompt-format auto or raw"
    );
    let prompt = tokenizer.encode_prompt(
        &options.prompt,
        matches!(options.prompt_format, PromptFormat::Raw),
    )?;
    let capacity = max_context_tokens
        .unwrap_or(MAX_CONTEXT_TOKENS)
        .min(MAX_CONTEXT_TOKENS)
        .min(config.context_length as usize);
    ensure!(
        capacity > 0,
        "--max-context-tokens must be greater than zero"
    );
    let max_tokens = options.max_tokens.unwrap_or(32);
    let active_capacity = prompt.len().checked_add(max_tokens)
        .filter(|&total| total <= capacity)
        .ok_or_else(|| anyhow::anyhow!(
            "Gemma 4 prompt ({} tokens) and output budget ({max_tokens}) exceed the {capacity}-token context limit",
            prompt.len()
        ))?;
    let mut sampler = sampler_from_options(options)?;
    if max_tokens == 0 {
        return Ok(String::new());
    }

    let mut session =
        Gemma4Session::load(context, path, model.data_offset, &config, active_capacity)?;
    eprintln!(
        "[gemma4] text context={capacity}, allocated_context={active_capacity}, prompt_tokens={}, prefill_chunk={PREFILL_ROWS}",
        prompt.len()
    );
    let mut logits = vec![0.0; config.vocab_size as usize];
    let mut chunks = prompt.chunks(PREFILL_ROWS).peekable();
    let mut processed = 0;
    while let Some(chunk) = chunks.next() {
        let final_logits = chunks.peek().is_none().then_some(logits.as_mut_slice());
        session.forward(chunk, final_logits)?;
        processed += chunk.len();
        if prompt.len() > 4096 && (processed % 4096 == 0 || processed == prompt.len()) {
            eprintln!("[gemma4] prefilled {processed}/{} tokens", prompt.len());
        }
    }
    let mut output = Vec::with_capacity(max_tokens);
    for index in 0..max_tokens {
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "Gemma 4 returned nonfinite logits at output token {index}"
        );
        let id = if options.top_k == Some(1) {
            sampler.sample_greedy(&logits)?
        } else {
            sampler.sample(&logits)?
        } as u32;
        if tokenizer.is_stop(id) {
            break;
        }
        output.push(id);
        if index + 1 < max_tokens {
            session.forward(&[id], Some(&mut logits))?;
        }
    }
    Ok(tokenizer.decode(&output))
}
