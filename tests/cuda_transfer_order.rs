#![cfg(all(feature = "cuda", nvcc))]

use anyhow::{ensure, Result};
use m40_llm::cuda::{CudaContext, CudaStream, DeviceBuffer};

/// Immediate readers on both nonblocking streams must see the new row.
/// Neither reader relies on Q8 kernels or an allocation after the copy.
#[test]
#[ignore = "requires an isolated M40"]
fn pageable_upload_is_ready_for_both_consumer_streams() -> Result<()> {
    let ctx = CudaContext::new_m40()?;
    for elements in [8192, 151936, 16 * 11008, 64 * 11008] {
        let bytes = elements * size_of::<f32>();
        let input = DeviceBuffer::new_tagged(&ctx, bytes, "transfer:input")?;
        let zeros = DeviceBuffer::new_tagged(&ctx, bytes, "transfer:zeros")?;
        let decode = DeviceBuffer::new_tagged(&ctx, bytes, "transfer:decode")?;
        let prefill = DeviceBuffer::new_tagged(&ctx, bytes, "transfer:prefill")?;
        let mut host = vec![0.0f32; elements];
        let mut readback = vec![f32::NAN; elements];
        // Fence the initial fixtures only. Every allocation has exactly
        // elements FP32 slots, and no stream is using these buffers yet.
        unsafe {
            ctx.memcpy_h2d(zeros.as_mut_ptr(), host.as_ptr().cast(), bytes)?;
            ctx.memcpy_h2d(input.as_mut_ptr(), host.as_ptr().cast(), bytes)?;
            ctx.memcpy_d2h(readback.as_mut_ptr().cast(), input.as_ptr(), bytes)?;
        }
        assert_eq!(host, readback);
        for iteration in 1..=16 {
            for (i, value) in host.iter_mut().enumerate() {
                *value = (i + iteration * elements) as f32;
            }
            // Finish both consumers before reading the result or reusing
            // the input. All arrays are disjoint and live until then.
            unsafe {
                ctx.memcpy_h2d(input.as_mut_ptr(), host.as_ptr().cast(), bytes)?;
                ctx.residual_add_f32_async(
                    input.as_ptr(),
                    zeros.as_ptr(),
                    decode.as_mut_ptr(),
                    elements,
                )?;
                ctx.memcpy_d2d_async(
                    prefill.as_mut_ptr(),
                    input.as_ptr(),
                    bytes,
                    CudaStream::Prefill,
                )?;
            }
            ctx.synchronize_stream(CudaStream::Decode)?;
            ctx.synchronize_stream(CudaStream::Prefill)?;
            for (stream, output) in [("decode", &decode), ("prefill", &prefill)] {
                unsafe {
                    ctx.memcpy_d2h(readback.as_mut_ptr().cast(), output.as_ptr(), bytes)?;
                }
                for (index, (&actual, &expected)) in readback.iter().zip(&host).enumerate() {
                    ensure!(
                        actual == expected,
                        "{stream} stale upload: {elements} floats, iteration {iteration}, index {index}, got {actual}, expected {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}
