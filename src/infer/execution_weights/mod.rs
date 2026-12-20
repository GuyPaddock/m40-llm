//! Model-local, lossless Q8_0 execution weights. The original GGUF upload
//! stays available for multi-row products and unselected tensor families.

use super::DeviceTensorView;
use crate::gguf::GgmlDType;
use anyhow::{ensure, Context, Result};

#[cfg(feature = "cuda")]
mod cache;
#[cfg(feature = "cuda")]
pub use cache::{Q8ExecutionCache, Q8ExecutionStats};
mod config;
pub(super) use config::Preparation;
#[cfg(feature = "cuda")]
mod device;
mod pair;
#[cfg(test)]
mod tests;

const BLOCK_BYTES: usize = 34;

/// One identity per validated model view. Only Q8_0 tensors can be admitted,
/// so the dtype is implicit. Offsets are relative to the tensor data section.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct Q8SourceIdentity {
    model_sha256: [u8; 32],
    name: String,
    offset: usize,
    bytes: usize,
    input: usize,
    output: usize,
}

impl Q8SourceIdentity {
    pub(super) fn new(model_sha256: [u8; 32], name: &str, view: &DeviceTensorView) -> Result<Self> {
        ensure!(!name.trim().is_empty(), "empty Q8 tensor name");
        ensure!(view.dtype == GgmlDType::Q8_0, "{name} is not Q8_0");
        let &[input, output] = view.shape.as_slice() else {
            anyhow::bail!("{name} must be a rank-two Q8_0 matrix");
        };
        let (input, output) = (usize::try_from(input)?, usize::try_from(output)?);
        view.validate_q8_matrix(name, input, output)?;
        ensure!(
            view.strides == [output, 1],
            "{name} has invalid logical strides"
        );
        let offset = usize::try_from(view.byte_offset)?;
        offset
            .checked_add(view.nbytes)
            .context("Q8_0 source extent overflow")?;
        Ok(Self {
            model_sha256,
            name: name.to_owned(),
            offset,
            bytes: view.nbytes,
            input,
            output,
        })
    }

    pub(super) fn resident_bytes(&self) -> usize {
        self.bytes
    }

    /// Preserve the two scale bytes and all 32 signed codes, in native
    /// column/block order. No FP16 round trip or column padding.
    pub(super) fn pack(&self, weights: &[u8]) -> Result<HostQ8ExecutionWeight> {
        let source = weights
            .get(self.offset..self.offset + self.bytes)
            .with_context(|| format!("{} exceeds the weights blob", self.name))?;
        let scale_bytes = (source.len() / BLOCK_BYTES) * 2;
        let mut scales = Vec::new();
        let mut values = Vec::new();
        scales.try_reserve_exact(scale_bytes)?;
        values.try_reserve_exact(source.len() - scale_bytes)?;
        for block in source.chunks_exact(BLOCK_BYTES) {
            scales.extend_from_slice(&block[..2]);
            values.extend_from_slice(&block[2..]);
        }
        Ok(HostQ8ExecutionWeight {
            source: self.clone(),
            scales,
            values,
        })
    }
}

#[derive(Debug)]
pub(super) struct HostQ8ExecutionWeight {
    source: Q8SourceIdentity,
    scales: Vec<u8>,
    values: Vec<u8>,
}

#[cfg(all(test, feature = "cuda", nvcc))]
mod projection_tests;
