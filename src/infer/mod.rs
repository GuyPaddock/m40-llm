#![allow(dead_code)]

mod batch;
mod embeddings;
mod execution_weights;
mod forward;
mod gemm;
mod kv;
mod load;
mod logits;
mod mapping;
mod meta;
mod tensor_views;
mod types;
#[cfg(feature = "cuda")]
mod workspace;

#[cfg(feature = "cuda")]
pub use batch::VarlenPrefillPlan;
pub use batch::{
    BatchMetadata, BatchSequence, BucketStats, BucketedBatch, LengthBucket, PackedSequenceOffsets,
    VarlenPrefillTile, VarlenPrefillTileSelection,
};
#[cfg(feature = "cuda")]
pub use execution_weights::{Q8ExecutionCache, Q8ExecutionStats};
#[cfg(feature = "cuda")]
pub use forward::{ForwardBatchItem, ForwardPrefillSequence};
#[cfg(feature = "cuda")]
pub use kv::with_exact_block_staging;
pub(crate) use logits::Prediction;
pub use types::{DeviceTensorView, LoadedModel, ModelConfig, StandardLayerWeights};
