//! Build the complete selection before allocating any execution planes.
use super::config::Joint;
use super::device::{DevicePair, DeviceQ8ExecutionWeight};
use super::pair::Pair;
use super::{HostQ8ExecutionWeight, Preparation, Q8SourceIdentity};
use crate::cuda::CudaContext;
use crate::infer::{DeviceTensorView, LoadedModel};
use anyhow::{ensure, Context, Result};
use ring::digest;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

#[derive(Debug, Default, serde::Serialize)]
pub struct Q8ExecutionStats {
    pub tensors: usize,
    pub pairs: usize,
    pub packed: bool,
    pub pair_bytes: usize,
    pub original_bytes: usize,
    pub resident_bytes: usize,
    pub largest_host_planes: usize,
    pub hash_seconds: f64,
    pub pack_seconds: f64,
    pub setup_seconds: f64,
}

/// Bound to the model's uploaded GGUF pointers and context. The empty
/// default never hashes, repacks or allocates device memory.
#[derive(Debug, Default)]
pub struct Q8ExecutionCache {
    weights: HashMap<usize, DeviceQ8ExecutionWeight>,
    // Ownership control only. Never expose these copies to fallback GEMV.
    _retained: Vec<DeviceQ8ExecutionWeight>,
    pairs: HashMap<usize, (usize, DevicePair)>,
    stats: Q8ExecutionStats,
}

impl Q8ExecutionCache {
    pub fn stats(&self) -> &Q8ExecutionStats {
        &self.stats
    }

    pub(in crate::infer) fn prepare(
        model: &LoadedModel,
        config: Preparation,
        file: &[u8],
    ) -> Result<Self> {
        let start = Instant::now();
        let sha = digest::digest(&digest::SHA256, file).as_ref().try_into()?;
        let hash_seconds = start.elapsed().as_secs_f64();
        let mut cache = Self::build(model, config, sha, DeviceQ8ExecutionWeight::upload)?;
        cache.stats.hash_seconds = hash_seconds;
        cache.stats.setup_seconds = start.elapsed().as_secs_f64();
        Ok(cache)
    }

    fn build(
        model: &LoadedModel,
        config: Preparation,
        sha: [u8; 32],
        mut upload: impl FnMut(&CudaContext, &HostQ8ExecutionWeight) -> Result<DeviceQ8ExecutionWeight>,
    ) -> Result<Self> {
        ensure!(
            !model.d_weights_base.is_null(),
            "missing original GGUF upload"
        );
        ensure!(
            model.device_tensors.len() == model.gguf.tensors.len(),
            "duplicate or missing GGUF tensor name"
        );
        let mut addresses = HashSet::new();
        let mut plan = Vec::new();
        let mut joint = Vec::new();
        let mut duplicates = Vec::new();
        let mut select = |view: &DeviceTensorView| -> Result<_> {
            let mut matches = model
                .device_tensors
                .iter()
                .filter(|(_, v)| v.dptr == view.dptr);
            let (name, original) = matches.next().context("Q8 tensor not in model")?;
            ensure!(matches.next().is_none(), "ambiguous Q8 source {name}");
            let ptr = model.tensor_device_ptr(name, original)? as usize;
            ensure!(addresses.insert(ptr), "duplicate prepared Q8 source {name}");
            let source = Q8SourceIdentity::new(sha, name, original)?;
            ensure!(
                source == Q8SourceIdentity::new(sha, name, view)?,
                "Q8 source mismatch for {name}"
            );
            Ok((ptr, source))
        };
        if config.joint != Joint::Native || config.packed {
            let c = &model.model_config;
            ensure!(
                c.architecture == "qwen2"
                    && c.block_count == 36
                    && c.embedding_length == 2048
                    && c.feed_forward_length == 11008
                    && c.attention_head_count == 16
                    && c.attention_head_count_kv == 2
                    && c.attention_key_length == 128,
                "experimental Q8 requires Qwen2.5-3B geometry"
            );
        }
        for i in 0..model.model_config.block_count as usize {
            let layer = model.map_standard_layer(i)?;
            plan.push(select(&layer.w_down)?);
            if config.packed {
                for (view, n) in [
                    (&layer.wq, 2048),
                    (&layer.wk, 256),
                    (&layer.wv, 256),
                    (&layer.wo, 2048),
                ] {
                    ensure!(
                        model.is_q8_projection(view.dptr, 2048, n)?,
                        "packed attention needs Q8_0 matrices"
                    );
                }
            }
            if config.joint != Joint::Native {
                ensure!(
                    (layer.d_model, layer.hidden_dim) == (2048, 11008),
                    "unexpected Q8 FFN shape"
                );
                let gate = select(&layer.w_gate)?;
                let up = select(&layer.w_up)?;
                if config.joint == Joint::RetainSplit {
                    duplicates.extend([gate.clone(), up.clone()]);
                }
                joint.push((gate.0, up.0, Pair::new(gate.1, up.1)?));
            }
        }
        let total = config.admit(
            plan.iter()
                .chain(&duplicates)
                .map(|(_, s)| s.resident_bytes())
                .chain(joint.iter().map(|(_, _, pair)| pair.bytes)),
        )?;
        let mut stats = Q8ExecutionStats {
            packed: config.packed,
            tensors: plan.len() + duplicates.len(),
            original_bytes: model.weights_len,
            ..Default::default()
        };
        let mut weights = HashMap::with_capacity(plan.len());
        let mut retained = Vec::with_capacity(duplicates.len());
        let selected = plan.len();
        for (index, (ptr, source)) in plan.into_iter().chain(duplicates).enumerate() {
            let start = Instant::now();
            let host = source.pack(&model.host_weights)?;
            stats.pack_seconds += start.elapsed().as_secs_f64();
            stats.largest_host_planes = stats
                .largest_host_planes
                .max(host.scales.len() + host.values.len());
            let weight = upload(&model.cuda, &host)?;
            ensure!(
                weight.source == source
                    && weight.belongs_to(&model.cuda)
                    && weight.resident_bytes() == source.resident_bytes(),
                "invalid prepared Q8 upload for {}",
                source.name
            );
            stats.resident_bytes += weight.resident_bytes();
            if index < selected {
                weights.insert(ptr, weight);
            } else {
                retained.push(weight);
            }
        }
        let mut pairs = HashMap::with_capacity(joint.len());
        for (gate, up, pair) in joint {
            let start = Instant::now();
            let host = pair.pack(&model.host_weights)?;
            stats.pack_seconds += start.elapsed().as_secs_f64();
            stats.largest_host_planes = stats.largest_host_planes.max(pair.bytes);
            let device = DevicePair::upload(&model.cuda, pair, &host)?;
            stats.pair_bytes += device.resident_bytes();
            stats.resident_bytes += device.resident_bytes();
            pairs.insert(gate, (up, device));
        }
        stats.pairs = pairs.len();
        ensure!(
            stats.resident_bytes == total,
            "prepared Q8 allocation differs from plan"
        );
        Ok(Self {
            weights,
            pairs,
            stats,
            _retained: retained,
        })
    }
}

#[cfg(all(test, nvcc))]
mod tests {
    use super::*;
    use crate::gguf::load_gguf;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires the pinned Qwen Q8_0 checkpoint and isolated M40"]
    fn joint_rejects_bad_plans_before_upload_and_drops_partial_owners() -> Result<()> {
        let path =
            PathBuf::from(std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("set Qwen GGUF")?);
        let initial = CudaContext::total_device_bytes();
        let mut model =
            LoadedModel::load_with_preparation(load_gguf(&path)?, std::fs::read(&path)?, -1, None)?;
        for (joint, bytes) in [
            (Joint::Only, 2_586_968_064usize),
            (Joint::RetainSplit, 4_311_613_440),
        ] {
            let mut config = Preparation {
                joint,
                budget: bytes - 1,
                packed: false,
            };
            let err =
                Q8ExecutionCache::build(&model, config, [0; 32], |_, _| panic!("over budget"))
                    .unwrap_err();
            assert!(err.to_string().contains(&format!("needs {bytes} bytes")));
            config.budget = bytes;
            model.model_config.attention_head_count_kv = 4;
            let err = Q8ExecutionCache::build(&model, config, [0; 32], |_, _| {
                panic!("unsupported geometry")
            })
            .unwrap_err();
            assert!(err.to_string().contains("geometry"));
            model.model_config.attention_head_count_kv = 2;
            let mut calls = 0;
            let err = Q8ExecutionCache::build(&model, config, [0; 32], |ctx, host| {
                calls += 1;
                if calls == 2 {
                    assert_eq!(
                        CudaContext::total_device_bytes(),
                        initial + model.weights_len + 23_953_408
                    );
                    anyhow::bail!("interrupted upload");
                }
                DeviceQ8ExecutionWeight::upload(ctx, host)
            })
            .unwrap_err();
            assert_eq!(err.to_string(), "interrupted upload");
            assert_eq!(
                CudaContext::total_device_bytes(),
                initial + model.weights_len
            );
        }
        drop(model);
        assert_eq!(CudaContext::total_device_bytes(), initial);
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Qwen2.5-3B Q8_0 model on an isolated M40"]
    fn qwen_preparation_owns_only_admitted_tensors() -> Result<()> {
        let path =
            PathBuf::from(std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("set Qwen GGUF")?);
        let load = |config| {
            LoadedModel::load_with_preparation(load_gguf(&path)?, std::fs::read(&path)?, -1, config)
        };
        let down = Preparation::down(823 << 20);
        let initial = CudaContext::total_device_bytes();
        let mut native = load(None)?;
        assert!(native.q8_execution.weights.is_empty());
        let original = native.weights_len;
        assert_eq!(CudaContext::total_device_bytes(), initial + original);
        let insufficient = Preparation::down(822 << 20);
        let err = Q8ExecutionCache::build(&native, insufficient, [0; 32], |_, _| {
            panic!("over-budget upload")
        })
        .unwrap_err();
        assert!(err.to_string().contains("needs 862322688 bytes"));
        let mut calls = 0;
        let err = Q8ExecutionCache::build(&native, down, [0; 32], |ctx, host| {
            calls += 1;
            if calls == 2 {
                assert_eq!(
                    CudaContext::total_device_bytes(),
                    initial + original + 23953408
                );
                anyhow::bail!("injected failure after layer 0");
            }
            DeviceQ8ExecutionWeight::upload(ctx, host)
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "injected failure after layer 0");
        assert_eq!(CudaContext::total_device_bytes(), initial + original);
        let name = "blk.0.ffn_down.weight";
        let ptr = native.device_tensors[name].dptr;
        let alias = "blk.1.ffn_down.weight";
        let other = native.device_tensors[alias].dptr;
        native.device_tensors.get_mut(alias).unwrap().dptr = ptr;
        let reject = |model: &LoadedModel| {
            Q8ExecutionCache::build(model, down, [0; 32], |_, _| {
                panic!("invalid identity upload")
            })
            .unwrap_err()
            .to_string()
        };
        assert!(reject(&native).contains("ambiguous Q8 source"));
        native.device_tensors.get_mut(alias).unwrap().dptr = other;
        native.device_tensors.get_mut(name).unwrap().dptr = ptr.wrapping_byte_add(2);
        assert!(reject(&native).contains("!= base"));
        native.device_tensors.get_mut(name).unwrap().dptr = ptr;

        let prepared = load(Some(down))?;
        let cache = &prepared.q8_execution;
        assert_eq!(cache.stats.tensors, 36);
        assert_eq!(cache.stats.original_bytes, original);
        assert_eq!(cache.stats.resident_bytes, 862322688);
        assert_eq!(cache.stats.largest_host_planes, 23953408);
        assert_eq!(cache.weights.len(), 36);
        let expected = "4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d";
        for (&ptr, weight) in &cache.weights {
            assert!(weight.source.name.ends_with(".ffn_down.weight"));
            assert_eq!(
                prepared.device_tensors[&weight.source.name].dptr as usize,
                ptr
            );
            assert!(weight.belongs_to(&prepared.cuda));
            assert!(!weight.belongs_to(&native.cuda));
            for (byte, hex) in weight
                .source
                .model_sha256
                .iter()
                .zip(expected.as_bytes().chunks_exact(2))
            {
                assert_eq!(*byte, u8::from_str_radix(std::str::from_utf8(hex)?, 16)?);
            }
        }
        let live = original + cache.stats.resident_bytes;
        assert_eq!(CudaContext::total_device_bytes(), initial + original + live);
        drop(native);
        assert_eq!(CudaContext::total_device_bytes(), initial + live);
        let owner = prepared.cuda.clone();
        drop(prepared);
        assert_eq!(CudaContext::total_device_bytes(), initial + original);
        drop(owner);
        assert_eq!(CudaContext::total_device_bytes(), initial);
        Ok(())
    }
}

impl Q8ExecutionCache {
    pub(in crate::infer) fn pair(
        &self,
        model: &LoadedModel,
        gate: *const std::ffi::c_void,
        up: *const std::ffi::c_void,
        k: i32,
        n: i32,
    ) -> Result<Option<&DevicePair>> {
        if self.pairs.is_empty() {
            return Ok(None);
        }
        let (expected_up, device) = self
            .pairs
            .get(&(gate as usize))
            .context("unknown prepared gate")?;
        ensure!(*expected_up == up as usize, "mismatched prepared up");
        for (source, ptr) in [(&device.sources.gate, gate), (&device.sources.up, up)] {
            let view = model
                .device_tensor(&source.name)
                .context("prepared pair source removed")?;
            ensure!(
                source.input == k as usize
                    && source.output == n as usize
                    && model.tensor_device_ptr(&source.name, view)? == ptr
                    && source.offset as u64 == view.byte_offset
                    && source.bytes == view.nbytes
                    && view.strides == [source.output, 1]
                    && view.shape == [source.input as u64, source.output as u64]
                    && view.dtype == crate::gguf::GgmlDType::Q8_0,
                "stale prepared pair identity"
            );
        }
        Ok(Some(device))
    }
    /// Recheck the selected model view before handing device planes to
    /// the single-row kernel. Native GEMV owns all unselected weights.
    pub(in crate::infer) fn lookup(
        &self,
        model: &LoadedModel,
        ptr: *const std::ffi::c_void,
        k: i32,
        n: i32,
    ) -> Result<Option<&DeviceQ8ExecutionWeight>> {
        let Some(weight) = self.weights.get(&(ptr as usize)) else {
            return Ok(None);
        };
        let source = &weight.source;
        let view = model
            .device_tensor(&source.name)
            .context("prepared Q8 source removed")?;
        ensure!(
            weight.belongs_to(&model.cuda)
                && model.tensor_device_ptr(&source.name, view)? == ptr
                && source.input == k as usize
                && source.output == n as usize
                && view.byte_offset == source.offset as u64
                && view.nbytes == source.bytes
                && view.strides == [source.output, 1]
                && view.shape == [source.input as u64, source.output as u64]
                && view.dtype == crate::gguf::GgmlDType::Q8_0,
            "stale prepared Q8 identity for {}",
            source.name
        );
        Ok(Some(weight))
    }
}
