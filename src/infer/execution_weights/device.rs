//! Device planes are always owned together and outlive all borrowed launches.
use super::{HostQ8ExecutionWeight, Q8SourceIdentity};
use crate::cuda::{CudaContext, DeviceBuffer};
use anyhow::{ensure, Result};

#[derive(Debug)]
pub(in crate::infer) struct DeviceQ8ExecutionWeight {
    pub(super) source: Q8SourceIdentity,
    pub(super) scales: DeviceBuffer,
    pub(super) values: DeviceBuffer,
}

impl DeviceQ8ExecutionWeight {
    pub(in crate::infer) fn upload(
        ctx: &CudaContext,
        host: &HostQ8ExecutionWeight,
    ) -> Result<Self> {
        Self::upload_with(ctx, host, DeviceBuffer::new_tagged)
    }

    fn upload_with(
        ctx: &CudaContext,
        host: &HostQ8ExecutionWeight,
        allocate: impl FnMut(&CudaContext, usize, &str) -> Result<DeviceBuffer>,
    ) -> Result<Self> {
        let (scales, values) =
            upload_planes(ctx, &host.source.name, &host.scales, &host.values, allocate)?;
        Ok(Self {
            source: host.source.clone(),
            scales,
            values,
        })
    }

    pub(in crate::infer) fn resident_bytes(&self) -> usize {
        self.scales.bytes() + self.values.bytes()
    }

    pub(in crate::infer) fn belongs_to(&self, ctx: &CudaContext) -> bool {
        self.scales.belongs_to(ctx) && self.values.belongs_to(ctx)
    }
}

#[cfg(all(test, nvcc))]
mod tests {
    use super::*;
    use crate::gguf::GgmlDType;
    use crate::infer::DeviceTensorView;

    #[test]
    #[ignore = "requires an isolated M40 for device accounting"]
    fn q8_execution_plane_lifetime() -> Result<()> {
        let initial = CudaContext::total_device_bytes();
        let ctx = CudaContext::new_m40()?;
        let other = CudaContext::new_m40()?;
        let view = DeviceTensorView {
            dtype: GgmlDType::Q8_0,
            shape: vec![64, 3],
            strides: vec![3, 1],
            byte_offset: 0,
            nbytes: 204,
            dptr: std::ptr::null_mut(),
        };
        let blob: Vec<_> = (0..204).map(|i| (i * 13 + 127) as u8).collect();
        let host = Q8SourceIdentity::new([1; 32], "output.weight", &view)?.pack(&blob)?;
        let mut count = 0;
        let error = DeviceQ8ExecutionWeight::upload_with(&ctx, &host, |context, bytes, tag| {
            count += 1;
            if count == 2 {
                assert_eq!(CudaContext::total_device_bytes(), initial + 12);
                anyhow::bail!("injected values allocation failure");
            }
            DeviceBuffer::new_tagged(context, bytes, tag)
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "injected values allocation failure");
        assert_eq!(CudaContext::total_device_bytes(), initial);
        let weight = DeviceQ8ExecutionWeight::upload(&ctx, &host)?;
        assert!(weight.belongs_to(&ctx.clone()));
        assert!(!weight.belongs_to(&other));
        assert_eq!(weight.source, host.source);
        assert_eq!(weight.resident_bytes(), 204);
        assert_eq!(CudaContext::total_device_bytes(), initial + 204);
        for (plane, expected) in [
            (&weight.scales, &host.scales),
            (&weight.values, &host.values),
        ] {
            let mut actual = vec![0_u8; plane.bytes()];
            // Copy the full plane into a same-sized host allocation.
            unsafe {
                ctx.memcpy_d2h(actual.as_mut_ptr().cast(), plane.as_ptr(), plane.bytes())?;
            }
            assert_eq!(&actual, expected);
        }
        drop(ctx);
        assert_eq!(CudaContext::total_device_bytes(), initial + 204);
        drop(weight);
        drop(other);
        assert_eq!(CudaContext::total_device_bytes(), initial);
        Ok(())
    }
}

impl DeviceQ8ExecutionWeight {
    /// # Safety
    /// Both pointers must refer to disjoint FP32 buffers on ctx with
    /// lengths given by this matrix. Keep them alive through prefill sync.
    pub(in crate::infer) unsafe fn project(
        &self,
        ctx: &CudaContext,
        x: *const std::ffi::c_void,
        y: *mut std::ffi::c_void,
        sync: bool,
    ) -> Result<()> {
        ctx.q8_split_row(
            x,
            &self.scales,
            &self.values,
            y,
            self.source.output as i32,
            self.source.input as i32,
            sync,
        )
    }
}

fn upload_planes(
    ctx: &CudaContext,
    source_name: &str,
    scales: &[u8],
    values: &[u8],
    mut allocate: impl FnMut(&CudaContext, usize, &str) -> Result<DeviceBuffer>,
) -> Result<(DeviceBuffer, DeviceBuffer)> {
    let mut plane = |bytes: &[u8], name: &str| -> Result<DeviceBuffer> {
        let tag = format!("q8_execution:{}:{name}", source_name);
        let owner = allocate(ctx, bytes.len(), &tag)?;
        ensure!(
            owner.bytes() == bytes.len() && owner.belongs_to(ctx),
            "invalid allocation for {tag}"
        );
        // Synchronous setup. The buffer owns exactly bytes.len() bytes
        // on this context and drops immediately on a failed transfer.
        unsafe {
            ctx.memcpy_h2d(owner.as_mut_ptr(), bytes.as_ptr().cast(), bytes.len())?;
        }
        Ok(owner)
    };
    let scales = plane(scales, "scales")?;
    let values = plane(values, "values")?;
    Ok((scales, values))
}

#[derive(Debug)]
pub(in crate::infer) struct DevicePair {
    pub(super) sources: super::pair::Pair,
    scales: DeviceBuffer,
    values: DeviceBuffer,
}

impl DevicePair {
    pub(super) fn upload(
        ctx: &CudaContext,
        sources: super::pair::Pair,
        host: &super::pair::HostPair,
    ) -> Result<Self> {
        let (scales, values) = upload_planes(
            ctx,
            &format!("joint:{}", sources.gate.name),
            &host.scales,
            &host.values,
            DeviceBuffer::new_tagged,
        )?;
        ensure!(
            scales.bytes() + values.bytes() == sources.bytes,
            "joint Q8 size mismatch"
        );
        Ok(Self {
            sources,
            scales,
            values,
        })
    }
    pub(super) fn resident_bytes(&self) -> usize {
        self.scales.bytes() + self.values.bytes()
    }

    /// # Safety
    /// The input, gate, up and hidden buffers have the checked matrix
    /// dimensions, do not overlap and stay allocated through prefill sync.
    pub(in crate::infer) unsafe fn launch(
        &self,
        ctx: &CudaContext,
        x: *const std::ffi::c_void,
        outputs: [*mut std::ffi::c_void; 3],
    ) -> Result<()> {
        ctx.q8_joint(
            x,
            &self.scales,
            &self.values,
            outputs,
            self.sources.gate.output,
            self.sources.gate.input,
        )
    }
}
