use super::meta::dtype_size_bytes;
use super::DeviceTensorView;
use crate::gguf::{GgmlDType, GgufTensor};
use anyhow::{Context, Result};
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

impl DeviceTensorView {
    /// GGUF stores a complete scale and 32 signed bytes for every Q8_0 block.
    /// A ragged inner dimension cannot borrow padding from the next column.
    pub(super) fn validate_q8_matrix(&self, name: &str, k: usize, n: usize) -> Result<()> {
        let layout = dtype_size_bytes(GgmlDType::Q8_0).expect("Q8_0 layout");
        anyhow::ensure!(
            k > 0
                && n > 0
                && k.is_multiple_of(layout.block_elems)
                && i32::try_from(k).is_ok()
                && i32::try_from(n).is_ok(),
            "{name} invalid Q8_0 dimensions K={k}, N={n}. K must be divisible by 32"
        );
        let row = (k / layout.block_elems)
            .checked_mul(layout.block_bytes)
            .context("Q8_0 column stride overflow")?;
        let bytes = row.checked_mul(n).context("Q8_0 matrix size overflow")?;
        anyhow::ensure!(
            self.nbytes == bytes && self.byte_offset.is_multiple_of(2),
            "{name} needs {bytes} Q8_0 bytes at a two-byte aligned offset, got {} at {}",
            self.nbytes,
            self.byte_offset
        );
        Ok(())
    }
}

fn contiguous_layout(shape: &[u64]) -> Result<(Vec<usize>, usize)> {
    if shape.is_empty() {
        anyhow::bail!("tensor shape must be non-empty");
    }
    let mut strides_rev = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for (dim_idx, &dim) in shape.iter().enumerate().rev() {
        if dim == 0 {
            anyhow::bail!("tensor dim {dim_idx} must be > 0");
        }
        strides_rev.push(stride);
        let dim_usize =
            usize::try_from(dim).with_context(|| format!("dim {dim_idx} does not fit in usize"))?;
        stride = stride
            .checked_mul(dim_usize)
            .context("stride overflow while building tensor view")?;
    }
    strides_rev.reverse();
    Ok((strides_rev, stride))
}

#[allow(clippy::collapsible_if)]
pub(super) fn build_device_tensor_views(
    tensors: &[GgufTensor],
    weights_len: usize,
) -> Result<HashMap<String, DeviceTensorView>> {
    let mut map = HashMap::with_capacity(tensors.len());
    for t in tensors {
        if t.shape.is_empty() {
            anyhow::bail!("tensor '{}' has empty shape", t.name);
        }
        if let Some((idx, _)) = t.shape.iter().enumerate().find(|(_, &d)| d == 0) {
            anyhow::bail!("tensor '{}' has zero in dimension {}", t.name, idx);
        }
        // Compute size and perform bounds/alignment checks
        let offset_usize: usize = t
            .offset
            .try_into()
            .context("tensor offset does not fit in usize")?;
        let layout = dtype_size_bytes(t.dtype)
            .with_context(|| format!("tensor '{}' unsupported dtype: {:?}", t.name, t.dtype))?;
        // Known element size: check shape product and bounds within weights_len
        let (strides, n_elems) = contiguous_layout(&t.shape)
            .with_context(|| format!("tensor '{}' layout computation failed", t.name))?;
        let n_blocks = n_elems.div_ceil(layout.block_elems);
        let need = n_blocks
            .checked_mul(layout.block_bytes)
            .context("tensor size overflow")?;
        let end = offset_usize
            .checked_add(need)
            .context("tensor end offset overflow")?;
        let nbytes = need;
        let end_ok = end <= weights_len;
        if !end_ok {
            anyhow::bail!(
                "tensor '{}' overflows weights blob or starts beyond end (off={}, nbytes={}, total={})",
                t.name, offset_usize, nbytes, weights_len
            );
        }
        let align = match t.dtype {
            GgmlDType::F16 => 2usize,
            GgmlDType::F32 => 4usize,
            _ => 1usize,
        };
        if !offset_usize.is_multiple_of(align) {
            anyhow::bail!(
                "tensor '{}' offset {} misaligned for {:?} (align {})",
                t.name,
                offset_usize,
                t.dtype,
                align
            );
        }
        let view = DeviceTensorView {
            dtype: t.dtype,
            shape: t.shape.clone(),
            strides,
            byte_offset: t.offset,
            nbytes,
            #[cfg(feature = "cuda")]
            dptr: std::ptr::null_mut(),
        };
        map.insert(t.name.clone(), view);
    }
    Ok(map)
}

/// Bind validated byte offsets only after the complete blob has been uploaded.
#[cfg(feature = "cuda")]
pub(super) fn bind_device_pointers(
    views: &mut HashMap<String, DeviceTensorView>,
    base: *mut c_void,
) -> Result<()> {
    let log = std::env::var("M40LLM_TENSOR_VIEW_LOG").ok().as_deref() == Some("1");
    for (name, view) in views {
        let offset = usize::try_from(view.byte_offset)?;
        view.dptr = (base as usize)
            .checked_add(offset)
            .context("device pointer offset overflow")? as *mut c_void;
        if log {
            eprintln!(
                "[cuda] tensor_view: name={name}, base={base:?}, offset={offset}, ptr={:?}",
                view.dptr
            );
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tensor_view_tests {
    use super::*;

    /// After upload the pointer must address the tensor within the blob.
    #[test]
    fn device_pointer_matches_base_and_offset() {
        let tensors = vec![GgufTensor {
            name: "w".to_string(),
            dtype: GgmlDType::F16,
            shape: vec![2, 2],
            offset: 8,
        }];
        let base = 0x1000usize as *mut c_void;
        let mut views = build_device_tensor_views(&tensors, 64).expect("views");
        bind_device_pointers(&mut views, base).expect("bind");
        let w = views.get("w").expect("tensor view");
        assert_eq!(w.dptr as usize, base as usize + 8);
    }

    /// Validated views remain unbound without a successful upload.
    #[test]
    fn null_device_base_keeps_tensor_ptr_null() {
        let tensors = vec![GgufTensor {
            name: "w".to_string(),
            dtype: GgmlDType::F16,
            shape: vec![1, 1],
            offset: 0,
        }];
        let views = build_device_tensor_views(&tensors, 16).expect("views");
        let w = views.get("w").expect("tensor view");
        assert!(w.dptr.is_null());
    }
}
