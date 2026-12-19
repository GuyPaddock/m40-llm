use super::device::DeviceQ8ExecutionWeight;
use super::*;
use crate::cuda::{CudaContext, CudaStream, DeviceBuffer};

fn upload<T: Copy>(ctx: &CudaContext, data: &[T]) -> Result<DeviceBuffer> {
    let owner = DeviceBuffer::new_tagged(ctx, std::mem::size_of_val(data), "q8_fixture")?;
    unsafe {
        ctx.memcpy_h2d(owner.as_mut_ptr(), data.as_ptr().cast(), owner.bytes())?;
    }
    Ok(owner)
}

// Include a final partial four-column tile, guard words, signed bytes,
// zero scales, cancellation and a second iteration of the block loop.
fn compare(ctx: &CudaContext, k: usize, near_tie: bool) -> Result<()> {
    let n = 7;
    let blocks = k / 32;
    let mut x = vec![0.0f32; k];
    let mut bytes = vec![0u8; 34 * n * blocks];
    if near_tie {
        x[0] = 2048.0;
        x[8] = -2048.0;
        x[16] = 2.0f32.powi(-13);
        x[32] = 2.0f32.powi(-14);
        bytes[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        bytes[2..34].fill(1);
        let start = 34 * (blocks + 1);
        bytes[start..start + 3].copy_from_slice(&[0, 0x3c, 1]);
    } else {
        for (i, value) in x.iter_mut().enumerate().skip(32) {
            *value = ((i * 47 % 331) as f32 - 165.0) / 77.0;
        }
        for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
            let scale = [0u16, 0x3c00, 0x285b, 0xa777, 0x3101][i % 5];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = (i * 13 + j * 79) as u8;
            }
        }
    }
    let view = DeviceTensorView {
        dtype: GgmlDType::Q8_0,
        shape: vec![k as u64, n as u64],
        strides: vec![n, 1],
        byte_offset: 0,
        nbytes: bytes.len(),
        dptr: std::ptr::null_mut(),
    };
    let host = Q8SourceIdentity::new([1; 32], "projection", &view)?.pack(&bytes)?;
    let weight = DeviceQ8ExecutionWeight::upload(ctx, &host)?;
    let original = upload(ctx, &bytes)?;
    let input = upload(ctx, &x)?;
    let run = |group, sync| -> Result<Vec<u32>> {
        let guard = 0x7fc0_f00du32;
        let mut result = vec![guard; n + 2];
        let output = upload(ctx, &result)?;
        let y = output.as_mut_ptr().wrapping_byte_add(4);
        let a = input.as_ptr();
        // The inner n floats are writable. Wait before either readback or drop.
        unsafe {
            match group {
                0 => ctx.gemm_f32xq8_0_gguf_f32(a, original.as_ptr(), y, 1, n as i32, k as i32)?,
                32 => weight.project(ctx, a, y, sync)?,
                8 => ctx.q8_split_row(
                    a,
                    &weight.scales,
                    &weight.values,
                    y,
                    n as i32,
                    k as i32,
                    sync,
                    8,
                )?,
                _ => unreachable!(),
            }
            if !sync {
                ctx.synchronize_stream(CudaStream::Prefill)?;
            }
            ctx.memcpy_d2h(result.as_mut_ptr().cast(), output.as_ptr(), output.bytes())?;
        }
        assert_eq!([result[0], result[n + 1]], [guard; 2]);
        assert!(result[1..=n].iter().all(|&v| f32::from_bits(v).is_finite()));
        Ok(result[1..=n].to_vec())
    };
    let native = run(0, true)?;
    for sync in [true, false] {
        assert_eq!(
            run(32, sync)?,
            native,
            "k={k} sync={sync} near_tie={near_tie}"
        );
    }
    if near_tie {
        let old = run(8, true)?;
        assert_eq!(&native[..2], &[x[16].to_bits(), x[32].to_bits()]);
        assert_eq!(&old[..2], &[0, x[32].to_bits()]);
        assert_eq!(native[2..], [0; 5]);
        assert_eq!(old[2..], [0; 5]);
        eprintln!("k={k} native={native:?} group8={old:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires M40"]
fn split_row_matches_native_and_detects_changed_greedy_order() -> Result<()> {
    let ctx = CudaContext::new_m40()?;
    for k in [2048, 11008] {
        compare(&ctx, k, true)?;
        compare(&ctx, k, false)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned Qwen Q8_0 checkpoint and isolated M40"]
fn dispatch_uses_only_selected_single_rows() -> Result<()> {
    use crate::infer::LoadedModel;
    use crate::profile;
    let path = std::path::PathBuf::from(
        std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("set Qwen GGUF")?,
    );
    let mut model = LoadedModel::load_with_preparation(
        crate::gguf::load_gguf(&path)?,
        std::fs::read(&path)?,
        -1,
        Some(Preparation {
            down: true,
            vocabulary: true,
            budget: 1138 << 20,
        }),
    )?;
    let layer = model.map_standard_layer(0)?;
    let head = model.map_lm_head()?.1;
    for (view, selected) in [(&layer.w_down, true), (&head, true), (&layer.w_up, false)] {
        let k = view.shape[0] as usize;
        let n = view.shape[1] as usize;
        let ctx = &model.cuda;
        let values: Vec<f32> = (0..4 * k)
            .map(|i| ((i * 43 % 351) as f32 - 175.0) / 133.0)
            .collect();
        let input = upload(ctx, &values)?;
        let output = DeviceBuffer::new_tagged(ctx, 4 * n * 4, "q8_full_output")?;
        let a = input.as_ptr();
        let b = view.dptr;
        let y = output.as_mut_ptr();
        for rows in [1usize, 2, 4] {
            let read = || -> Result<Vec<u32>> {
                let mut bits = vec![0u32; rows * n];
                unsafe {
                    ctx.memcpy_d2h(bits.as_mut_ptr().cast(), y, bits.len() * 4)?;
                }
                assert!(bits.iter().all(|&v| f32::from_bits(v).is_finite()));
                Ok(bits)
            };
            let (m, n, k) = (rows as i32, n as i32, k as i32);
            // All allocations cover the maximum four rows. Poison outputs
            // between launches so a missing write cannot reuse the reference.
            unsafe {
                ctx.gemm_f32xq8_0_gguf_f32(a, b, y, m, n, k)?;
            }
            let expected = read()?;
            let poison = vec![f32::NAN; expected.len()];
            for sync in [true, false] {
                unsafe {
                    ctx.memcpy_h2d(y, poison.as_ptr().cast(), poison.len() * 4)?;
                    profile::reset();
                    if sync {
                        model.matmul_f32xf16_gguf_f32(a, b, y, m, n, k)?;
                    } else {
                        model.matmul_f32xf16_gguf_f32_async(a, b, y, m, n, k)?;
                        ctx.synchronize_stream(CudaStream::Prefill)?;
                    }
                }
                let ops = profile::snapshot().by_op;
                let split = selected && rows == 1;
                assert_eq!(
                    ops.get("q8_split_row").map_or(0, |op| op.launches),
                    u64::from(split)
                );
                assert_eq!(
                    ops.get("gemm_f32xq8_0_gguf_f32")
                        .map_or(0, |op| op.launches),
                    u64::from(!split)
                );
                let actual = read()?;
                assert_eq!(
                    actual.iter().zip(&expected).position(|(a, b)| a != b),
                    None,
                    "rows={rows} n={n} sync={sync}"
                );
            }
        }
    }
    let name = "blk.0.ffn_down.weight";
    let view = model.device_tensors.get_mut(name).unwrap();
    view.strides[0] += 1;
    let ptr = view.dptr;
    let err = model
        .q8_execution
        .lookup(&model, ptr, 11008, 2048)
        .unwrap_err();
    assert!(err.to_string().contains("stale prepared Q8 identity"));
    Ok(())
}

#[test]
#[ignore = "requires M40"]
fn device_greedy_respects_stable_softmax_ties() -> Result<()> {
    use crate::sampling::{Sampler, SamplerConfig};
    let ctx = CudaContext::new_m40()?;
    let token = DeviceBuffer::new_tagged(&ctx, 4, "test_token")?;
    let mut sampler = Sampler::new(SamplerConfig {
        top_k: Some(1),
        ..Default::default()
    });
    let mut distant = vec![-8.0; 151936];
    distant[151645] = 7.0;
    distant[511] = 7.0;
    let mut stop = distant.clone();
    stop[511] = -8.0;
    for (values, expected) in [
        (vec![0.0, -0.0], Some(0)),
        (vec![1.0], Some(0)),
        (vec![-1.0, -1.0, -1.0], Some(0)),
        (distant, Some(511)),
        (stop, Some(151645)),
        (vec![0.0, 1.0e-9], None),
        (vec![0.0, 1.0e-4], Some(1)),
        (vec![f32::NEG_INFINITY, f32::NEG_INFINITY], None),
        (vec![1.0, f32::NAN], None),
        (vec![1.0, f32::INFINITY], None),
    ] {
        let input = upload(&ctx, &values)?;
        let got = unsafe { ctx.q8_greedy_token(input.as_ptr(), values.len(), &token)? };
        assert_eq!(got, expected);
        if let Some(id) = got {
            assert_eq!(id as usize, sampler.sample(&values)?);
        }
    }
    assert_eq!(sampler.sample(&[0.0, 1.0e-9])?, 0);
    assert_eq!(sampler.sample_greedy(&[0.0, 1.0e-9])?, 1);
    Ok(())
}
