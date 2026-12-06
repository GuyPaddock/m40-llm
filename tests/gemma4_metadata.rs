use anyhow::{Context, Result};
use m40_llm::gemma4::{Gemma4Config, Gemma4Tokenizer};
use m40_llm::gguf::{load_gguf, GgmlDType, GgufValue};
use std::collections::HashMap;
use std::path::PathBuf;

/// Preserve spaces, adjacency-based merges, newline runs, and byte fallback.
#[test]
fn test_gemma4_tokenizer_preserves_text_boundaries() -> Result<()> {
    use m40_llm::gguf::GgufScalar::{Str, U32};

    let strings = |values: &[&str]| {
        GgufValue::Array(values.iter().map(|value| Str((*value).into())).collect())
    };
    let metadata = HashMap::from([
        (
            "tokenizer.ggml.model".into(),
            GgufValue::Scalar(Str("gemma4".into())),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            strings(&[
                "<bos>", "<eos>", "<unk>", "a", "b", "ab", "▁", "▁ab", "\n", "\n\n", "<0xC3>",
                "<0xA9>",
            ]),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(
                [3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 6, 6]
                    .into_iter()
                    .map(U32)
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.merges".into(), strings(&["a b", "▁ ab"])),
        (
            "tokenizer.ggml.bos_token_id".into(),
            GgufValue::Scalar(U32(0)),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            GgufValue::Scalar(U32(1)),
        ),
        (
            "tokenizer.ggml.unknown_token_id".into(),
            GgufValue::Scalar(U32(2)),
        ),
    ]);
    let tokenizer = Gemma4Tokenizer::from_metadata(&metadata)?;
    let ids = tokenizer.encode_prompt("<bos> ab\n\né", true)?;
    assert_eq!(ids, [0, 7, 9, 10, 11]);
    assert_eq!(tokenizer.decode(&ids), " ab\n\né");
    assert!(tokenizer.is_stop(1));
    Ok(())
}

/// Check the two reported GGUFs against the pinned llama.cpp tokenizer and
/// their distinct local/global projection layout, without loading weights.
#[test]
#[ignore = "requires both Gemma 4 12B GGUFs in M40LLM_GEMMA4_MODELS"]
fn test_reported_gemma4_12b_ggufs_match_reference_metadata() -> Result<()> {
    let directory = PathBuf::from(
        std::env::var_os("M40LLM_GEMMA4_MODELS").context("set M40LLM_GEMMA4_MODELS")?,
    );
    for (filename, global_query_dtype) in [
        ("gemma-4-12b-it-Q8_0.gguf", GgmlDType::Q8_0),
        ("gemma-4-12b-it-UD-Q8_K_XL.gguf", GgmlDType::F16),
    ] {
        let path = directory.join(filename);
        let file_len = path.metadata()?.len();
        let model = load_gguf(&path)?;
        let config = Gemma4Config::from_gguf(&model, file_len)?;
        assert_eq!(
            config
                .layers
                .iter()
                .filter(|layer| layer.is_sliding)
                .count(),
            40
        );
        assert_eq!(config.layers[0].head_dim, 256);
        assert_eq!(config.layers[0].kv_heads, 8);
        assert!(config.layers[0].value.is_some());
        assert_eq!(config.layers[5].head_dim, 512);
        assert_eq!(config.layers[5].kv_heads, 1);
        assert!(config.layers[5].value.is_none());
        assert_eq!(config.layers[5].query.dtype, global_query_dtype);
        assert_eq!(config.embeddings.offset, config.output.offset);

        let tokenizer = Gemma4Tokenizer::from_metadata(&model.metadata)?;
        assert_eq!(
            tokenizer.encode_prompt("Hello! Are you there?", false)?,
            [
                2, 105, 2364, 107, 9259, 236888, 9354, 611, 993, 236881, 106, 107, 105, 4368, 107,
                100, 45518, 107, 101
            ]
        );
        assert!(tokenizer.is_stop(1));
        assert!(tokenizer.is_stop(106));
        assert!(Gemma4Config::from_gguf(&model, file_len - 4096).is_err());
    }
    Ok(())
}
