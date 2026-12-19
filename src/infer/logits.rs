use super::LoadedModel;
#[cfg(feature = "cuda")]
use crate::cuda::CudaStream;
#[cfg(feature = "cuda")]
use crate::cuda::DeviceBuffer;
#[cfg(feature = "cuda")]
use crate::timing;
#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::Result;
use std::ffi::c_void;

pub(crate) enum Prediction {
    Logits(Vec<f32>),
    #[cfg(feature = "cuda")]
    Greedy(u32),
}

#[cfg(feature = "cuda")]
impl Prediction {
    pub(crate) fn into_logits(self) -> Result<Vec<f32>> {
        match self {
            Self::Logits(row) => Ok(row),
            Self::Greedy(_) => anyhow::bail!("expected a complete logit vector"),
        }
    }
}

impl LoadedModel {
    /// # Safety
    /// Compute logits = H (1xD f32) × W^T (D×V f16) -> (1xV f32) using device GEMM and return host Vec<f32>.
    pub unsafe fn logits_from_hidden_gpu(&self, d_hidden_f32: *const c_void) -> Result<Vec<f32>> {
        let total_start = std::time::Instant::now();
        let (_name, _lm, d_model, vocab, _tied) = self.map_lm_head()?;
        #[cfg(feature = "cuda")]
        {
            let logits_bytes = vocab
                .checked_mul(std::mem::size_of::<f32>())
                .context("logits byte size overflow")?;
            let hidden_bytes = d_model
                .checked_mul(std::mem::size_of::<f32>())
                .context("hidden byte size overflow")?;
            let d_logits = DeviceBuffer::new_tagged(&self.cuda, logits_bytes, "logits:gpu_f32")?;
            let d_norm_hidden = if self.map_output_norm()?.is_some() {
                Some(DeviceBuffer::new_tagged(
                    &self.cuda,
                    hidden_bytes,
                    "logits:gpu_norm_hidden_f32",
                )?)
            } else {
                None
            };
            let result = self.logits_from_hidden_into(
                d_hidden_f32,
                d_logits.as_mut_ptr(),
                d_norm_hidden.as_ref().map(DeviceBuffer::as_mut_ptr),
            );
            timing::log("logits.gpu.total", total_start.elapsed());
            result
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (d_hidden_f32, d_model, vocab, total_start);
            unreachable!("logits_from_hidden_gpu requires CUDA")
        }
    }
}

impl LoadedModel {
    /// # Safety
    /// Reuses caller-owned device scratch for output-norm staging and logits.
    #[cfg(feature = "cuda")]
    pub unsafe fn logits_from_hidden_into(
        &self,
        d_hidden_f32: *const c_void,
        d_logits: *mut c_void,
        d_norm_hidden: Option<*mut c_void>,
    ) -> Result<Vec<f32>> {
        self.predict_from_hidden_into(d_hidden_f32, d_logits, d_norm_hidden, None)?
            .into_logits()
    }

    /// # Safety
    /// Same scratch contract as logits_from_hidden_into. A supplied
    /// token slot must be separate from logits and both hidden buffers.
    #[cfg(feature = "cuda")]
    pub(crate) unsafe fn predict_from_hidden_into(
        &self,
        d_hidden_f32: *const c_void,
        d_logits: *mut c_void,
        d_norm_hidden: Option<*mut c_void>,
        token: Option<&DeviceBuffer>,
    ) -> Result<Prediction> {
        let (name, lm, d_model, vocab, _) = self.map_lm_head()?;
        let d_w = self.tensor_device_ptr(&name, &lm)?;
        // Ensure any decode-stream work producing the final hidden state has
        // completed before this path (including optional output-norm) reads it.
        self.cuda.stream_wait_for_stream(
            CudaStream::Prefill,
            CudaStream::Decode,
            "hidden_to_logits_stream",
        )?;
        let hidden_for_logits = if let Some((norm_name, norm)) = self.map_output_norm()? {
            let norm_start = std::time::Instant::now();
            let d_norm_w = self.tensor_device_ptr(&norm_name, &norm)?;
            let d_norm_hidden =
                d_norm_hidden.context("missing d_norm_hidden scratch for output norm logits")?;
            self.run_rms_norm_weighted(
                d_hidden_f32,
                d_norm_w,
                norm.dtype,
                d_norm_hidden,
                1,
                d_model as u32,
                self.model_config.layer_norm_epsilon,
            )?;
            timing::log("logits.output_norm", norm_start.elapsed());
            d_norm_hidden as *const c_void
        } else {
            d_hidden_f32
        };
        let gemm_start = std::time::Instant::now();
        self.matmul_f32xf16_gguf_f32_async(
            hidden_for_logits,
            d_w,
            d_logits,
            1,
            vocab as i32,
            d_model as i32,
        )
        .with_context(|| format!("lm_head GEMM failed: m=1 n={vocab} k={d_model} tensor={name}"))?;
        timing::log("logits.lm_head_gemm", gemm_start.elapsed());
        if let Some(slot) = token {
            anyhow::ensure!(
                lm.dtype == crate::gguf::GgmlDType::Q8_0,
                "device sampling requires a Q8 head"
            );
            // Both native and split projections produce logits on prefill.
            // The synchronous token read also fences a full-row fallback.
            if let Some(id) = self.cuda.q8_greedy_token(d_logits, vocab, slot)? {
                return Ok(Prediction::Greedy(id));
            }
        } else {
            self.cuda.synchronize_stream(CudaStream::Prefill)?;
        }
        let bytes_logits = vocab
            .checked_mul(std::mem::size_of::<f32>())
            .context("logits byte size overflow")?;
        let mut host = vec![0u8; bytes_logits];
        let copy_start = std::time::Instant::now();
        self.cuda
            .memcpy_d2h(host.as_mut_ptr() as *mut c_void, d_logits, bytes_logits)?;
        timing::log("logits.copy_d2h", copy_start.elapsed());
        let mut logits = Vec::with_capacity(vocab);
        for ch in host.chunks_exact(4) {
            logits.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(Prediction::Logits(logits))
    }

    /// # Safety
    /// The hidden pointer must address d_model aligned f32 values on the device
    /// in CUDA builds or in host memory in non-CUDA builds.
    pub unsafe fn logits_from_hidden(&self, d_hidden_f32: *const c_void) -> Result<Vec<f32>> {
        #[cfg(feature = "cuda")]
        let total_start = std::time::Instant::now();
        let head = match self.map_lm_head() {
            Ok(head) => Some(head),
            Err(error) if self.dedicated_lm_head().is_some() => return Err(error),
            Err(_) => None,
        };
        if let Some((name, lm, d_model, vocab, _)) = head {
            #[cfg(not(feature = "cuda"))]
            let _ = &name;
            #[cfg(feature = "cuda")]
            {
                let _ = (name, lm);
                let bytes_hidden = d_model
                    .checked_mul(std::mem::size_of::<f32>())
                    .context("hidden byte size overflow")?;
                let bytes_logits = vocab
                    .checked_mul(std::mem::size_of::<f32>())
                    .context("logits byte size overflow")?;
                let d_logits = DeviceBuffer::new_tagged(&self.cuda, bytes_logits, "logits:f32")?;
                let d_norm_hidden = if self.map_output_norm()?.is_some() {
                    Some(DeviceBuffer::new_tagged(
                        &self.cuda,
                        bytes_hidden,
                        "logits:output_norm_f32",
                    )?)
                } else {
                    None
                };
                let result = self.logits_from_hidden_into(
                    d_hidden_f32,
                    d_logits.as_mut_ptr(),
                    d_norm_hidden.as_ref().map(DeviceBuffer::as_mut_ptr),
                );
                timing::log("logits.total", total_start.elapsed());
                return result;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let hidden =
                    unsafe { std::slice::from_raw_parts(d_hidden_f32.cast::<f32>(), d_model) };
                let off = usize::try_from(lm.byte_offset)?;
                let weights = self
                    .host_weights
                    .get(off..)
                    .and_then(|blob| blob.get(..lm.nbytes))
                    .ok_or_else(|| anyhow::anyhow!("output head exceeds host weight storage"))?;
                let dot = |row: &[u8]| -> Result<f32> {
                    match lm.dtype {
                        crate::gguf::GgmlDType::F16 => Ok(hidden
                            .iter()
                            .zip(row.chunks_exact(2))
                            .fold(0.0, |sum, (x, b)| {
                                sum + x * half::f16::from_le_bytes([b[0], b[1]]).to_f32()
                            })),
                        crate::gguf::GgmlDType::Q8_0 => Ok(hidden
                            .iter()
                            .zip(super::embeddings::q8_values(row))
                            .fold(0.0, |sum, (x, w)| sum + x * w)),
                        other => anyhow::bail!("unsupported host head dtype {other:?}"),
                    }
                };
                let stride = weights
                    .len()
                    .checked_div(vocab)
                    .ok_or_else(|| anyhow::anyhow!("empty vocabulary"))?;
                anyhow::ensure!(
                    stride > 0
                        && weights.len().is_multiple_of(vocab)
                        && (lm.dtype != crate::gguf::GgmlDType::F16
                            || d_model.checked_mul(2) == Some(stride)),
                    "invalid output column stride"
                );
                return weights.chunks_exact(stride).map(dot).collect();
            }
        }
        // Fallback: use tok_embeddings^T as lm_head on host
        // Resolve embeddings for fallback when lm_head absent
        let tok = self.find_tensor_any(&[
            "tok_embeddings.weight".to_string(),
            "token_embd.weight".to_string(),
            "token_embd".to_string(),
            "token_embeddings.weight".to_string(),
        ])?;
        if tok.dtype != crate::gguf::GgmlDType::F16
            || tok.shape
                != [
                    u64::from(self.model_config.vocab_size),
                    u64::from(self.model_config.embedding_length),
                ]
        {
            anyhow::bail!("fallback embeddings must be F16 [vocab, d_model]");
        }
        let vocab = tok.shape[0] as usize;
        let d_model = tok.shape[1] as usize;
        #[cfg(feature = "cuda")]
        let out_f = {
            let mut hidden = vec![0f32; d_model];
            self.cuda.memcpy_d2h(
                hidden.as_mut_ptr().cast(),
                d_hidden_f32,
                std::mem::size_of_val(hidden.as_slice()),
            )?;
            hidden
        };
        #[cfg(not(feature = "cuda"))]
        let out_f = unsafe { std::slice::from_raw_parts(d_hidden_f32.cast::<f32>(), d_model) };
        use half::f16;
        let row_bytes = d_model * 2;
        let mut logits = vec![0f32; vocab];
        for (v, logit_ref) in logits.iter_mut().enumerate().take(vocab) {
            #[cfg(feature = "cuda")]
            {
                let mut row_h = vec![0u8; row_bytes];
                let row_dev = self
                    .tensor_device_ptr("tok_embeddings", tok)?
                    .cast::<u8>()
                    .wrapping_add(v * row_bytes) as *const c_void;
                self.cuda
                    .memcpy_d2h(row_h.as_mut_ptr() as *mut c_void, row_dev, row_bytes)?;
                let mut acc = 0f32;
                for i in 0..d_model {
                    let lo = row_h[i * 2];
                    let hi = row_h[i * 2 + 1];
                    let val = f16::from_bits(u16::from_le_bytes([lo, hi])).to_f32();
                    acc += out_f[i] * val;
                }
                *logit_ref = acc;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let off = tok.byte_offset as usize + v * row_bytes;
                let row_slice = &self.host_weights[off..off + row_bytes];
                let mut acc = 0f32;
                for i in 0..d_model {
                    let lo = row_slice[i * 2];
                    let hi = row_slice[i * 2 + 1];
                    let val = f16::from_bits(u16::from_le_bytes([lo, hi])).to_f32();
                    acc += out_f[i] * val;
                }
                *logit_ref = acc;
            }
        }
        Ok(logits)
    }
}
