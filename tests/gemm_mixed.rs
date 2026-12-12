#![cfg(all(feature = "cuda", nvcc))]

mod cuda_env;

use anyhow::Result;
use m40_llm::cuda::DeviceBuffer;
use std::ffi::c_void;

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32s_to_halves_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = half::f16::from_f32(v).to_bits();
        out.push((bits & 0xFF) as u8);
        out.push((bits >> 8) as u8);
    }
    out
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
        .collect()
}

fn cpu_rowmajor_gemm_f32(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn cpu_gguf_gemm_f32(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[j * k + p];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

#[test]
fn gemm_f32xf16_f32_square_2x2() -> Result<()> {
    let ctx = match cuda_env::ctx_m40_or_skip() {
        Some(ctx) => ctx,
        None => return Ok(()),
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }
    let (m, k, n) = (2i32, 2i32, 2i32);
    let a = [1.0f32, 2.0, 3.0, 4.0]; // 2x2 f32
    let b = [5.0f32, 6.0, 7.0, 8.0]; // 2x2 f16
    let expect = cpu_rowmajor_gemm_f32(&a, &b, m as usize, n as usize, k as usize);

    let a_bytes = f32s_to_bytes(&a);
    let b_half = f32s_to_halves_bytes(&b);

    let bytes_a = (m * k * 4) as usize;
    let bytes_b = (k * n * 2) as usize;
    let bytes_c = (m * n * 4) as usize;

    let da = ctx.device_malloc(bytes_a)?;
    let db = ctx.device_malloc(bytes_b)?;
    let dc = ctx.device_malloc(bytes_c)?;

    unsafe {
        ctx.memcpy_h2d(da, a_bytes.as_ptr() as *const c_void, bytes_a)?;
        ctx.memcpy_h2d(db, b_half.as_ptr() as *const c_void, bytes_b)?;
        ctx.gemm_f32xf16_f32(da as *const c_void, db as *const c_void, dc, m, n, k)?;
    }

    let mut hc = vec![0u8; bytes_c];
    unsafe {
        ctx.memcpy_d2h(hc.as_mut_ptr() as *mut c_void, dc as *const c_void, bytes_c)?;
    }

    let got = bytes_to_f32s(&hc);
    for (g, e) in got.iter().zip(expect.iter()) {
        let diff = (g - e).abs();
        assert!(diff <= 1e-3, "got {:?} expect {:?}", got, expect);
    }

    unsafe {
        ctx.device_free(da)?;
        ctx.device_free(db)?;
        ctx.device_free(dc)?;
    }
    Ok(())
}

#[test]
fn gemm_f32xf16_f32_rectangular_1x3x2() -> Result<()> {
    let ctx = match cuda_env::ctx_m40_or_skip() {
        Some(ctx) => ctx,
        None => return Ok(()),
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }
    let (m, k, n) = (1i32, 3i32, 2i32);
    let a = [1.0f32, 2.0, 3.0]; // 1x3 f32
    let b = [4.0f32, 5.0, 6.0, 7.0, 8.0, 9.0]; // 3x2 f16 row-major
    let expect = cpu_rowmajor_gemm_f32(&a, &b, m as usize, n as usize, k as usize);

    let a_bytes = f32s_to_bytes(&a);
    let b_half = f32s_to_halves_bytes(&b);

    let bytes_a = (m * k * 4) as usize;
    let bytes_b = (k * n * 2) as usize;
    let bytes_c = (m * n * 4) as usize;

    let da = ctx.device_malloc(bytes_a)?;
    let db = ctx.device_malloc(bytes_b)?;
    let dc = ctx.device_malloc(bytes_c)?;

    unsafe {
        ctx.memcpy_h2d(da, a_bytes.as_ptr() as *const c_void, bytes_a)?;
        ctx.memcpy_h2d(db, b_half.as_ptr() as *const c_void, bytes_b)?;
        ctx.gemm_f32xf16_f32(da as *const c_void, db as *const c_void, dc, m, n, k)?;
    }

    let mut hc = vec![0u8; bytes_c];
    unsafe {
        ctx.memcpy_d2h(hc.as_mut_ptr() as *mut c_void, dc as *const c_void, bytes_c)?;
    }

    let got = bytes_to_f32s(&hc);
    for (g, e) in got.iter().zip(expect.iter()) {
        let diff = (g - e).abs();
        assert!(diff <= 1e-3, "got {:?} expect {:?}", got, expect);
    }

    unsafe {
        ctx.device_free(da)?;
        ctx.device_free(db)?;
        ctx.device_free(dc)?;
    }
    Ok(())
}

#[test]
fn gemm_f32xf16_gguf_f32_rectangular_1x3x2() -> Result<()> {
    let ctx = match cuda_env::ctx_m40_or_skip() {
        Some(ctx) => ctx,
        None => return Ok(()),
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }
    let (m, k, n) = (1i32, 3i32, 2i32);
    let a = [1.0f32, 2.0, 3.0];
    // Logical weight columns are [4, 6, 8] and [5, 7, 9], stored K-fastest as GGUF does.
    let b = [4.0f32, 6.0, 8.0, 5.0, 7.0, 9.0];
    let expect = cpu_gguf_gemm_f32(&a, &b, m as usize, n as usize, k as usize);

    let a_bytes = f32s_to_bytes(&a);
    let b_half = f32s_to_halves_bytes(&b);

    let bytes_a = (m * k * 4) as usize;
    let bytes_b = (k * n * 2) as usize;
    let bytes_c = (m * n * 4) as usize;

    let da = ctx.device_malloc(bytes_a)?;
    let db = ctx.device_malloc(bytes_b)?;
    let dc = ctx.device_malloc(bytes_c)?;

    unsafe {
        ctx.memcpy_h2d(da, a_bytes.as_ptr() as *const c_void, bytes_a)?;
        ctx.memcpy_h2d(db, b_half.as_ptr() as *const c_void, bytes_b)?;
        ctx.gemm_f32xf16_gguf_f32(da as *const c_void, db as *const c_void, dc, m, n, k)?;
    }

    let mut hc = vec![0u8; bytes_c];
    unsafe {
        ctx.memcpy_d2h(hc.as_mut_ptr() as *mut c_void, dc as *const c_void, bytes_c)?;
    }

    let got = bytes_to_f32s(&hc);
    for (g, e) in got.iter().zip(expect.iter()) {
        let diff = (g - e).abs();
        assert!(diff <= 1e-3, "got {:?} expect {:?}", got, expect);
    }

    unsafe {
        ctx.device_free(da)?;
        ctx.device_free(db)?;
        ctx.device_free(dc)?;
    }
    Ok(())
}

/// Repeated uploads must make the current GGUF weights available immediately
/// to the prefill stream, including the projection shape from issue #36.
#[test]
#[ignore = "requires M40 hardware"]
fn test_repeated_gguf_upload_is_ready_for_f16_projection() -> Result<()> {
    let ctx = cuda_env::ctx_m40()?;
    cuda_env::require_sm52(&ctx)?;

    let width = 3072;
    let input = vec![1.0; width];
    let input_bytes = f32s_to_bytes(&input);
    let device_input = DeviceBuffer::new_tagged(&ctx, input_bytes.len(), "upload:input")?;
    let device_output = DeviceBuffer::new_tagged(&ctx, input_bytes.len(), "upload:output")?;
    let mut output_bytes = vec![0; input_bytes.len()];
    let mut weights = vec![0.0; width * width];
    let mut weight_bytes = f32s_to_halves_bytes(&weights);
    unsafe {
        ctx.memcpy_h2d(
            device_input.as_mut_ptr(),
            input_bytes.as_ptr().cast(),
            input_bytes.len(),
        )?;
    }

    for scale in [0.25, -0.5, 1.0] {
        for (column_index, column) in weights.chunks_exact_mut(width).enumerate() {
            column.fill(scale * (column_index % 3) as f32);
        }
        for (encoded, weight) in weight_bytes.chunks_exact_mut(2).zip(&weights) {
            encoded.copy_from_slice(&half::f16::from_f32(*weight).to_le_bytes());
        }
        let device_weights = ctx.upload_weights(&weight_bytes)?;
        unsafe {
            ctx.gemm_f32xf16_gguf_f32(
                device_input.as_ptr(),
                device_weights,
                device_output.as_mut_ptr(),
                1,
                width as i32,
                width as i32,
            )?;
            ctx.memcpy_d2h(
                output_bytes.as_mut_ptr().cast(),
                device_output.as_ptr(),
                output_bytes.len(),
            )?;
        }
        let expected = cpu_gguf_gemm_f32(&input, &weights, 1, width, width);
        assert_eq!(bytes_to_f32s(&output_bytes), expected);
    }
    Ok(())
}

/// A failed optional allocation must leave existing weights usable by the
/// GGUF F16 projection fallback without an intervening CUDA operation.
#[test]
#[ignore = "requires M40 hardware"]
fn test_f16_projection_survives_allocation_failure() -> Result<()> {
    let ctx = cuda_env::ctx_m40()?;
    cuda_env::require_sm52(&ctx)?;

    let input = DeviceBuffer::new_tagged(&ctx, 8, "allocation fallback:input")?;
    let output = DeviceBuffer::new_tagged(&ctx, 8, "allocation fallback:output")?;
    let activations = [2.0_f32, 3.0];
    let mut result = [0.0_f32; 2];
    unsafe {
        ctx.memcpy_h2d(input.as_mut_ptr(), activations.as_ptr().cast(), 8)?;
    }
    let weights = ctx.upload_weights(&f32s_to_halves_bytes(&[1.0, 2.0, 3.0, 4.0]))?;

    let allocation = DeviceBuffer::new_tagged(&ctx, usize::MAX, "allocation fallback:oversized");
    assert!(allocation.is_err());
    unsafe {
        ctx.gemm_f32xf16_gguf_f32(input.as_ptr(), weights, output.as_mut_ptr(), 1, 2, 2)?;
        ctx.memcpy_d2h(result.as_mut_ptr().cast(), output.as_ptr(), 8)?;
    }
    assert_eq!(result, [8.0, 18.0]);
    Ok(())
}

/// Preserve GGUF matrix layout with the cuBLAS FP32 backend.
#[cfg(have_cublas)]
#[test]
#[ignore = "requires M40/cuBLAS hardware"]
fn materialized_gguf_f32_sgemm_matches_cpu_rectangular_2x3x4() -> Result<()> {
    let ctx = match cuda_env::ctx_m40_or_skip() {
        Some(ctx) => ctx,
        None => return Ok(()),
    };
    if let Err(e) = cuda_env::require_sm52(&ctx) {
        eprintln!("{}", e);
        return Ok(());
    }

    let (m, k, n) = (2i32, 3i32, 4i32);
    let a = [1.0f32, -2.0, 3.0, 0.5, 4.0, -1.0];
    let b = [
        0.25f32, 0.5, 0.75, -1.0, -1.25, 1.5, 2.0, -0.5, 0.125, 3.0, 2.5, -2.0,
    ];
    let expect = cpu_gguf_gemm_f32(&a, &b, m as usize, n as usize, k as usize);

    let a_bytes = f32s_to_bytes(&a);
    let b_half = f32s_to_halves_bytes(&b);

    let bytes_a = (m * k * 4) as usize;
    let bytes_b = (k * n * 2) as usize;
    let bytes_bt = (k * n * 4) as usize;
    let bytes_c = (m * n * 4) as usize;

    let da = ctx.device_malloc(bytes_a)?;
    let db = ctx.device_malloc(bytes_b)?;
    let dbt = ctx.device_malloc(bytes_bt)?;
    let dc = ctx.device_malloc(bytes_c)?;

    unsafe {
        ctx.memcpy_h2d(da, a_bytes.as_ptr() as *const c_void, bytes_a)?;
        ctx.memcpy_h2d(db, b_half.as_ptr() as *const c_void, bytes_b)?;
        ctx.materialize_gguf_f16_to_f32_colmajor_nt(db as *const c_void, dbt, n, k)?;
        ctx.gemm_f32xf32_f32(da as *const c_void, dbt as *const c_void, dc, m, n, k)?;
    }

    let mut hc = vec![0u8; bytes_c];
    unsafe {
        ctx.memcpy_d2h(hc.as_mut_ptr() as *mut c_void, dc as *const c_void, bytes_c)?;
    }

    let got = bytes_to_f32s(&hc);
    for (g, e) in got.iter().zip(expect.iter()) {
        let diff = (g - e).abs();
        assert!(diff <= 1e-3, "got {:?} expect {:?}", got, expect);
    }

    unsafe {
        ctx.device_free(da)?;
        ctx.device_free(db)?;
        ctx.device_free(dbt)?;
        ctx.device_free(dc)?;
    }
    Ok(())
}

#[path = "common/guarded_bytes.rs"]
mod guarded_bytes;

/// Compare both entry points to a CPU product of the decoded GGUF weights.
/// Exact dyadic operands keep the result independent of reduction order.
#[test]
fn q8_projection_preserves_guards_and_ignores_padding() -> Result<()> {
    use guarded_bytes::GuardedBytes;
    use m40_llm::cuda::CudaStream;

    let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
        return Ok(());
    };
    cuda_env::require_sm52(&ctx)?;
    for (m, k, n) in [
        (2usize, 35usize, 3usize),
        (1, 2048, 5),
        (1, 11008, 7),
        (9, 65, 17),
        (4, 64, 16),
        (3, 31, 1),
    ] {
        let input: Vec<f32> = (0..m * k)
            .map(|i| {
                if m > 1 && i < k {
                    0.0
                } else {
                    ((i % 11) as f32 - 5.0) * 0.125
                }
            })
            .collect();
        let mut weights = Vec::new();
        let mut bytes = Vec::new();
        for col in 0..n {
            for block in 0..k.div_ceil(32) {
                let scale = if (col + block) % 5 == 0 {
                    0.0
                } else {
                    ((col + block) % 3 + 1) as f32 / 64.0
                };
                bytes.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
                for lane in 0..32 {
                    let p = block * 32 + lane;
                    if p < k {
                        let q = ((p * 19 + col * 7) % 256) as u8;
                        bytes.push(q);
                        weights.push((q as i8 as f32) * scale);
                    } else {
                        bytes.push(127);
                    }
                }
            }
        }
        let reference = cpu_gguf_gemm_f32(&input, &weights, m, n, k);
        let a_bytes = f32s_to_bytes(&input);
        let a = GuardedBytes::new(&ctx, &a_bytes, 16)?;
        let b = GuardedBytes::new(&ctx, &bytes, 18)?;
        for asynchronous in [false, true] {
            let c = GuardedBytes::new(&ctx, &vec![0xff; m * n * 4], 16)?;
            unsafe {
                if asynchronous {
                    ctx.gemm_f32xq8_0_gguf_f32_async(
                        a.pointer(),
                        b.pointer(),
                        c.pointer(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )?;
                    ctx.synchronize_stream(CudaStream::Prefill)?;
                } else {
                    ctx.gemm_f32xq8_0_gguf_f32(
                        a.pointer(),
                        b.pointer(),
                        c.pointer(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )?;
                }
            }
            let actual = bytes_to_f32s(&c.read(&ctx)?);
            assert_eq!(
                actual, reference,
                "m={m} n={n} k={k} asynchronous={asynchronous}"
            );
            assert_eq!(a.read(&ctx)?, a_bytes);
            assert_eq!(b.read(&ctx)?, bytes);
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_q8_launch_before_touching_output() -> Result<()> {
    use guarded_bytes::GuardedBytes;
    let Some(ctx) = cuda_env::ctx_m40_or_skip() else {
        return Ok(());
    };
    cuda_env::require_sm52(&ctx)?;
    let a = GuardedBytes::new(&ctx, &[0; 128], 16)?;
    let b = GuardedBytes::new(&ctx, &[0; 34], 16)?;
    let c = GuardedBytes::new(&ctx, &[0xff; 4], 16)?;
    // The ABI rejects these arguments before any device buffer is accessed.
    unsafe {
        let result = ctx.gemm_f32xq8_0_gguf_f32_async(
            a.pointer(),
            b.pointer().byte_add(1),
            c.pointer(),
            1,
            1,
            32,
        );
        assert!(result.unwrap_err().to_string().ends_with("-3"));
        for (m, n, k) in [(0, 1, 32), (1, -1, 32), (1, 1, 0), (i32::MAX, 1, 32)] {
            let result = ctx.gemm_f32xq8_0_gguf_f32(a.pointer(), b.pointer(), c.pointer(), m, n, k);
            assert!(result.unwrap_err().to_string().ends_with("-4"));
        }
    }
    assert_eq!(c.read(&ctx)?, [0xff; 4]);
    Ok(())
}
