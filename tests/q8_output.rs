//! Use the same two-block, non-square projection on the host and the M40.
use anyhow::Result;
use m40_llm::gguf::{GgmlDType, GgufTensor};
use m40_llm::infer::LoadedModel;

#[cfg(feature = "cuda")]
mod cuda_env;
#[path = "common/tiny_gguf.rs"]
mod tiny_gguf;

fn fixture(dedicated: bool) -> Result<LoadedModel> {
    let cfg = tiny_gguf::TinyGgufConfig {
        d_model: 64,
        vocab: 128,
        ..Default::default()
    };
    let (mut gguf, _) = tiny_gguf::make_tied_identity_tiny_gguf(cfg);
    gguf.tensors.clear();
    let mut bytes = Vec::new();
    let names = ["tok_embeddings.weight", "output.weight"];
    for (index, name) in names.iter().take(1 + usize::from(dedicated)).enumerate() {
        gguf.tensors.push(GgufTensor {
            name: (*name).to_owned(),
            dtype: GgmlDType::Q8_0,
            shape: vec![64, 128],
            offset: bytes.len() as u64,
        });
        for token in 0..128u8 {
            for scale in [0.25f32, if index == 0 { 0.5 } else { -0.5 }] {
                bytes.extend_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for lane in 0..32u8 {
                    bytes.push(if lane == 0 { token } else { 0xff });
                }
            }
        }
    }
    LoadedModel::from_gguf(gguf, bytes, -1)
}

#[test]
fn full_q8_logits_use_dedicated_weights_then_tied_embeddings() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
            return Ok(());
        };
        cuda_env::require_sm52(&ctx)?;
    }
    for dedicated in [true, false] {
        let model = fixture(dedicated)?;
        let (name, _, width, vocab, tied) = model.map_lm_head()?;
        assert_eq!((width, vocab, tied), (64, 128, !dedicated));
        assert_eq!(
            name,
            if dedicated {
                "output.weight"
            } else {
                "tok_embeddings.weight"
            }
        );
        // Embedding 3 has (3,-1,...,-1) in each block, scaled by 1/4 and 1/2.
        #[cfg(not(feature = "cuda"))]
        let hidden = {
            let mut row = [-0.25f32; 64];
            row[0] = 0.75;
            row[32..].fill(-0.5);
            row[32] = 1.5;
            row
        };
        #[cfg(feature = "cuda")]
        let hidden = {
            let row = m40_llm::cuda::DeviceBuffer::new_tagged(&model.cuda, 64 * 4, "test:hidden")?;
            unsafe { model.load_token_embedding_to_f32(3, row.as_mut_ptr())? };
            row
        };
        let logits = unsafe { model.logits_from_hidden(hidden.as_ptr().cast())? };
        let scale = if dedicated { -3.0 / 16.0 } else { 5.0 / 16.0 };
        let expected: Vec<_> = (0..128).map(|i| scale * (3 * i + 31) as f32).collect();
        assert_eq!(logits, expected);
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
#[test]
fn host_generation_uses_the_embedding_width_in_both_orientations() -> Result<()> {
    use m40_llm::generate::{generate_text, GenerateOptions, PromptFormat};
    use m40_llm::kv_compression::KvCompressionConfig;
    let mut model = fixture(false)?;
    // The byte tokenizer supplies token 65. Its dot products increase
    // strictly with the output column number in this fixture.
    for shape in [[64, 128], [128, 64]] {
        let mut head = model.device_tensors["tok_embeddings.weight"].clone();
        head.shape = vec![64, 128];
        model
            .device_tensors
            .insert("output.weight".to_owned(), head);
        model
            .device_tensors
            .get_mut("tok_embeddings.weight")
            .unwrap()
            .shape = shape.to_vec();
        let result = generate_text(
            &model,
            GenerateOptions {
                prompt: "A".to_owned(),
                prompt_format: PromptFormat::Raw,
                max_tokens: Some(1),
                top_k: Some(1),
                seed: Some(0),
                kv_compression: KvCompressionConfig::dense_reference(),
                ..Default::default()
            },
        )?;
        assert_eq!(result.token_ids[result.prompt_token_len - 1], 65);
        assert_eq!(result.token_ids[result.prompt_token_len..], [127]);
    }
    Ok(())
}
