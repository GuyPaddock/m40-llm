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
    let run = |prepared: bool, sync| -> Result<Vec<u32>> {
        let guard = 0x7fc0_f00du32;
        let mut result = vec![guard; n + 2];
        let output = upload(ctx, &result)?;
        let y = output.as_mut_ptr().wrapping_byte_add(4);
        let a = input.as_ptr();
        // The inner n floats are writable. Wait before either readback or drop.
        unsafe {
            if prepared {
                weight.project(ctx, a, y, sync)?;
            } else {
                ctx.gemm_f32xq8_0_gguf_f32(a, original.as_ptr(), y, 1, n as i32, k as i32)?;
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
    let native = run(false, true)?;
    for sync in [true, false] {
        assert_eq!(
            run(true, sync)?,
            native,
            "k={k} sync={sync} near_tie={near_tie}"
        );
    }
    if near_tie {
        assert_eq!(&native[..2], &[x[16].to_bits(), x[32].to_bits()]);
        assert_eq!(native[2..], [0; 5]);
    }
    Ok(())
}

#[test]
#[ignore = "requires M40"]
fn split_row_preserves_native_bits_and_greedy_order() -> Result<()> {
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
        Some(Preparation::down(823 << 20)),
    )?;
    let layer = model.map_standard_layer(0)?;
    let head = model.map_lm_head()?.1;
    for (view, selected) in [(&layer.w_down, true), (&head, false), (&layer.w_up, false)] {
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

fn check_joint(
    ctx: &CudaContext,
    pair: &device::DevicePair,
    originals: [*const std::ffi::c_void; 2],
    x: &[f32],
    cancellation: bool,
) -> Result<()> {
    let n = pair.sources.gate.output;
    let k = pair.sources.gate.input;
    assert_eq!(x.len(), k);
    let input = upload(ctx, x)?;
    let poison = vec![0x7fc0_f00d_u32; n + 2];
    let outputs = [
        upload(ctx, &poison)?,
        upload(ctx, &poison)?,
        upload(ctx, &poison)?,
    ];
    let ptr = outputs
        .each_ref()
        .map(|v| v.as_mut_ptr().wrapping_byte_add(4));
    let read = || -> Result<Vec<Vec<u32>>> {
        outputs
            .iter()
            .map(|v| {
                let mut bits = vec![0u32; n + 2];
                unsafe {
                    ctx.memcpy_d2h(bits.as_mut_ptr().cast(), v.as_ptr(), v.bytes())?;
                }
                assert_eq!([bits[0], bits[n + 1]], [poison[0]; 2]);
                assert!(bits[1..=n].iter().all(|b| f32::from_bits(*b).is_finite()));
                Ok(bits[1..=n].to_vec())
            })
            .collect()
    };
    // Both original weights cover n columns of k values. The native
    // operations complete before reusing the guarded output buffers.
    unsafe {
        for i in 0..2 {
            ctx.gemm_f32xq8_0_gguf_f32(
                input.as_ptr(),
                originals[i],
                ptr[i],
                1,
                n as i32,
                k as i32,
            )?;
        }
        ctx.swiglu_f32(ptr[0], ptr[1], ptr[2], n)?;
    }
    let expected = read()?;
    if cancellation {
        assert_eq!(expected[0][0], 2.0f32.powi(-13).to_bits());
        assert_eq!(expected[1][0], 1.0f32.to_bits());
    }
    for v in &outputs {
        unsafe {
            ctx.memcpy_h2d(v.as_mut_ptr(), poison.as_ptr().cast(), v.bytes())?;
        }
    }
    unsafe {
        pair.launch(ctx, input.as_ptr(), ptr)?;
    }
    ctx.synchronize_stream(CudaStream::Prefill)?;
    for (name, (actual, reference)) in ["gate", "up", "swiglu"]
        .into_iter()
        .zip(read()?.iter().zip(&expected))
    {
        assert_eq!(
            actual.iter().zip(reference).position(|(a, b)| a != b),
            None,
            "first differing {name} column for K={k}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an isolated Tesla M40"]
fn joint_gate_up_preserves_native_order_and_guards() -> Result<()> {
    let initial = CudaContext::total_device_bytes();
    let ctx = CudaContext::new_m40()?;
    for k in [32usize, 2048, 4096] {
        let n = 7;
        let bytes = k / 32 * 34 * n;
        let view = |byte_offset| DeviceTensorView {
            dtype: GgmlDType::Q8_0,
            shape: vec![k as u64, n as u64],
            strides: vec![n, 1],
            byte_offset,
            nbytes: bytes,
            dptr: std::ptr::null_mut(),
        };
        let key = pair::Pair::new(
            Q8SourceIdentity::new([0; 32], "gate", &view(0))?,
            Q8SourceIdentity::new([0; 32], "up", &view(bytes as u64))?,
        )?;
        let mut blob = vec![0u8; bytes * 2];
        for (index, block) in blob.chunks_exact_mut(34).enumerate() {
            let scale = [0u16, 0x1bff, 0x8000, 0x2107, 0xabc1][index % 5];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (j, code) in block[2..].iter_mut().enumerate() {
                *code = (j * 71 + index * 13) as u8;
            }
        }
        for offset in [0, bytes] {
            blob[offset..offset + k / 32 * 34].fill(0);
            blob[offset..offset + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        blob[2..34].fill(1);
        blob[bytes + 2 + 17] = 1;
        blob[2 + 17] = 0;
        let host = key.pack(&blob)?;
        let pair = device::DevicePair::upload(&ctx, key, &host)?;
        let original = upload(&ctx, &blob)?;
        let weights = [
            original.as_ptr(),
            original.as_ptr().wrapping_byte_add(bytes),
        ];
        let mut x = vec![0f32; k];
        x[0] = 2048.0;
        x[8] = -2048.0;
        x[16] = 2.0f32.powi(-13);
        x[17] = 1.0;
        check_joint(&ctx, &pair, weights, &x, true)?;
        for (i, a) in x.iter_mut().enumerate().skip(32) {
            *a = ((i * 31 % 97) as f32 - 48.0) / 47.0;
        }
        x[..32].fill(0.0);
        check_joint(&ctx, &pair, weights, &x, false)?;
    }
    assert_eq!(CudaContext::total_device_bytes(), initial);
    Ok(())
}

#[test]
#[ignore = "requires the pinned Qwen Q8_0 checkpoint and isolated M40"]
fn joint_qwen_owns_and_executes_exact_pairs() -> Result<()> {
    use crate::infer::LoadedModel;
    use config::Joint;
    let path = std::path::PathBuf::from(
        std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("set Qwen GGUF")?,
    );
    let initial = CudaContext::total_device_bytes();
    for (joint, tensors, bytes) in [
        (Joint::Only, 36, 2_586_968_064usize),
        (Joint::RetainSplit, 108, 4_311_613_440),
    ] {
        let mut model = LoadedModel::load_with_preparation(
            crate::gguf::load_gguf(&path)?,
            std::fs::read(&path)?,
            -1,
            Some(Preparation {
                joint,
                budget: bytes,
                packed: false,
            }),
        )?;
        let cache = &model.q8_execution;
        let stats = cache.stats();
        eprintln!("{joint:?} {stats:?}");
        assert_eq!(stats.tensors, tensors);
        assert_eq!(stats.pairs, 36);
        assert_eq!(stats.pair_bytes, 1_724_645_376);
        assert_eq!(stats.resident_bytes, bytes);
        assert_eq!(stats.largest_host_planes, 47_906_816);
        assert_eq!(
            CudaContext::total_device_bytes(),
            initial + model.weights_len + bytes
        );
        for i in 0..36 {
            let layer = model.map_standard_layer(i)?;
            let (g, u) = (layer.w_gate.dptr, layer.w_up.dptr);
            assert!(cache.lookup(&model, g, 2048, 11008)?.is_none());
            assert!(cache.lookup(&model, u, 2048, 11008)?.is_none());
            assert!(cache.pair(&model, u, g, 2048, 11008).is_err());
            let other = model.map_standard_layer((i + 1) % 36)?.w_up.dptr;
            assert!(cache.pair(&model, g, other, 2048, 11008).is_err());
            assert!(cache.pair(&model, g, u, 2048, 11007).is_err());
            let pair = cache
                .pair(&model, g, u, 2048, 11008)?
                .context("missing pair")?;
            let x: Vec<f32> = (0..2048)
                .map(|j| (((j + i) * 31 % 97) as f32 - 48.0) / 47.0)
                .collect();
            check_joint(&model.cuda, pair, [g, u], &x, false)?;
        }
        let layer = model.map_standard_layer(0)?;
        model
            .device_tensors
            .get_mut("blk.0.ffn_up.weight")
            .unwrap()
            .nbytes -= 1;
        assert!(cache
            .pair(&model, layer.w_gate.dptr, layer.w_up.dptr, 2048, 11008)
            .is_err());
        drop(model);
        assert_eq!(CudaContext::total_device_bytes(), initial);
    }
    Ok(())
}
