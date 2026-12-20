//! Two FP16 scales per block, then alternating four-byte gate/up words.
use super::{Q8SourceIdentity, BLOCK_BYTES};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Pair {
    pub gate: Q8SourceIdentity,
    pub up: Q8SourceIdentity,
    pub bytes: usize,
}

pub(super) struct HostPair {
    pub scales: Vec<u8>,
    pub values: Vec<u8>,
}

impl Pair {
    pub fn new(gate: Q8SourceIdentity, up: Q8SourceIdentity) -> Result<Self> {
        ensure!(
            gate.model_sha256 == up.model_sha256
                && gate.name != up.name
                && gate.input == up.input
                && gate.output == up.output
                && gate.bytes == up.bytes,
            "joint Q8 requires two distinct matching matrices in the same model"
        );
        ensure!(
            gate.offset + gate.bytes <= up.offset || up.offset + up.bytes <= gate.offset,
            "overlapping gate and up sources"
        );
        ensure!(
            gate.input.is_multiple_of(32) && gate.input <= 4096,
            "joint Q8 needs at most 128 complete blocks per column"
        );
        let bytes = gate
            .bytes
            .checked_mul(2)
            .context("joint Q8 size overflow")?;
        Ok(Self { gate, up, bytes })
    }

    pub fn pack(&self, weights: &[u8]) -> Result<HostPair> {
        let source = |view: &Q8SourceIdentity| {
            weights
                .get(view.offset..view.offset + view.bytes)
                .with_context(|| format!("{} exceeds the weights blob", view.name))
        };
        let gate = source(&self.gate)?;
        let up = source(&self.up)?;
        let scale_bytes = gate.len() / BLOCK_BYTES * 4;
        let mut scales = Vec::new();
        let mut values = Vec::new();
        scales.try_reserve_exact(scale_bytes)?;
        values.try_reserve_exact(self.bytes - scale_bytes)?;
        for (g, u) in gate
            .chunks_exact(BLOCK_BYTES)
            .zip(up.chunks_exact(BLOCK_BYTES))
        {
            scales.extend_from_slice(&g[..2]);
            scales.extend_from_slice(&u[..2]);
            for (a, b) in g[2..].chunks_exact(4).zip(u[2..].chunks_exact(4)) {
                values.extend_from_slice(a);
                values.extend_from_slice(b);
            }
        }
        ensure!(
            scales.len() + values.len() == self.bytes,
            "incomplete Q8 pair"
        );
        Ok(HostPair { scales, values })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlDType;
    use crate::infer::DeviceTensorView;

    fn source(name: &str, offset: u64, k: u64) -> Result<Q8SourceIdentity> {
        let view = DeviceTensorView {
            dtype: GgmlDType::Q8_0,
            shape: vec![k, 3],
            strides: vec![3, 1],
            byte_offset: offset,
            nbytes: (k / 32 * 34 * 3) as usize,
            #[cfg(feature = "cuda")]
            dptr: std::ptr::null_mut(),
        };
        Q8SourceIdentity::new([9; 32], name, &view)
    }

    #[test]
    fn joint_words_recover_every_original_scale_and_signed_code() -> Result<()> {
        for k in [32, 2048, 4096] {
            let up = source("up", 6, k)?;
            let gate = source("gate", (up.bytes + 12) as u64, k)?;
            let pair = Pair::new(gate, up)?;
            let mut blob: Vec<_> = (0..pair.bytes + 12)
                .map(|i| ((i * 71) ^ (i >> 8)) as u8)
                .collect();
            for (i, bits) in [0_u16, 0x8000, 0x7bff].into_iter().enumerate() {
                let pos = pair.gate.offset + i * 34;
                blob[pos..pos + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let packed = pair.pack(&blob)?;
            for (role, view) in [&pair.gate, &pair.up].into_iter().enumerate() {
                let original = &blob[view.offset..view.offset + view.bytes];
                for (i, &expected) in original.iter().enumerate() {
                    let block = i / 34;
                    let byte = i % 34;
                    let actual = match byte {
                        0 | 1 => packed.scales[block * 4 + role * 2 + byte],
                        _ => {
                            packed.values
                                [block * 64 + (byte - 2) / 4 * 8 + role * 4 + (byte - 2) % 4]
                        }
                    };
                    assert_eq!(actual, expected, "role={role} byte={i}");
                }
            }
            assert!(pair.pack(&blob[..blob.len() - 1]).is_err());
        }
        Ok(())
    }

    #[test]
    fn pairing_rejects_aliases_cross_model_sources_and_unsupported_widths() -> Result<()> {
        let gate = source("gate", 0, 2048)?;
        let mut foreign = source("up", 65536, 2048)?;
        foreign.model_sha256 = [10; 32];
        for up in [
            foreign,
            source("gate", 65536, 2048)?,
            source("up", 2, 2048)?,
            source("up", 65536, 32)?,
        ] {
            assert!(Pair::new(gate.clone(), up).is_err());
        }
        assert!(Pair::new(source("gate", 0, 4128)?, source("up", 65536, 4128)?).is_err());
        Ok(())
    }
}
