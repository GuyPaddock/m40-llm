use super::tensor_views::build_device_tensor_views;
use super::{LoadedModel, ModelConfig};
use crate::cuda::CudaContext;
use crate::gguf::GgufModel;
use anyhow::{Context, Result};

impl LoadedModel {
    pub fn from_gguf(gguf: GgufModel, gguf_bytes: Vec<u8>, device_id: i32) -> Result<Self> {
        let data_off =
            usize::try_from(gguf.data_offset).context("GGUF data offset exceeds usize")?;
        if data_off > gguf_bytes.len() {
            anyhow::bail!(
                "GGUF data_offset {} beyond file size {}",
                data_off,
                gguf_bytes.len()
            );
        }
        #[cfg(feature = "gguf_ext")]
        let (model_config, typed_cfg) =
            ModelConfig::from_gguf_ext_bytes(&gguf_bytes, &gguf.metadata, &gguf.tensors)?;
        #[cfg(not(feature = "gguf_ext"))]
        let model_config = ModelConfig::from_metadata(&gguf.metadata, &gguf.tensors)?;

        let weights_len = gguf_bytes.len() - data_off;
        let device_tensors = build_device_tensor_views(&gguf.tensors, weights_len)?;
        let cuda = CudaContext::new(device_id)?;
        let weights_bytes = gguf_bytes[data_off..].to_vec();
        #[cfg(feature = "cuda")]
        let use_device_weights = std::env::var("M40LLM_ENABLE_NVCC")
            .map(|v| v != "0")
            .unwrap_or(cfg!(nvcc));
        #[cfg(feature = "cuda")]
        let d_base = if use_device_weights {
            cuda.upload_weights(&weights_bytes).ok()
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let device_tensors = {
            let mut views = device_tensors;
            if let Some(base) = d_base.filter(|ptr| !ptr.is_null()) {
                super::tensor_views::bind_device_pointers(&mut views, base)?;
            }
            views
        };

        Ok(Self {
            gguf,
            cuda,
            kv_cache: None,
            #[cfg(feature = "cuda")]
            forward_workspace: std::sync::Mutex::new(None),
            #[cfg(feature = "cuda")]
            materialized_weights: std::sync::Mutex::new(std::collections::HashMap::new()),
            device_tensors,
            weights_len,
            #[cfg(feature = "cuda")]
            d_weights_base: d_base.unwrap_or(std::ptr::null_mut()),
            host_weights: weights_bytes,
            model_config,
            #[cfg(feature = "gguf_ext")]
            typed_config: typed_cfg,
        })
    }
}
