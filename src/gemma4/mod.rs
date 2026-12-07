//! Gemma 4 12B text model metadata and tokenization.

mod config;
#[cfg(feature = "cuda")]
mod generate;
mod tokenizer;

pub use config::{Gemma4Config, Gemma4Layer, Gemma4Weight};
#[cfg(feature = "cuda")]
pub use generate::generate_gemma4_text;
pub use tokenizer::Gemma4Tokenizer;
