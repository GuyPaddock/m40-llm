//! Gemma 4 12B text model metadata and tokenization.

mod config;
mod tokenizer;

pub use config::{Gemma4Config, Gemma4Layer, Gemma4Weight};
pub use tokenizer::Gemma4Tokenizer;
