#![cfg(all(feature = "cuda", nvcc))]

use anyhow::{ensure, Result};
use half::f16;
use m40_llm::{
    cuda::{
        ffi_debug_read_kv_token, CudaContext, CudaStream, DeviceBuffer, ExactOldBacking, KVCache,
    },
    kv_compression::KvRepresentativePolicy,
};

fn upload(ctx: &CudaContext, values: &[f32], tag: &str) -> Result<DeviceBuffer> {
    let bytes = size_of_val(values);
    let buffer = DeviceBuffer::new_tagged(ctx, bytes, tag)?;
    let mut check = vec![f32::NAN; values.len()];
    unsafe {
        ctx.memcpy_h2d(buffer.as_mut_ptr(), values.as_ptr().cast(), bytes)?;
        ctx.memcpy_d2h(check.as_mut_ptr().cast(), buffer.as_ptr(), bytes)?;
    }
    assert_eq!(check, values);
    Ok(buffer)
}

/// An immediate first append and attention must observe initialized storage.
/// Prepare input buffers before creating the cache to avoid an accidental fence.
#[test]
#[ignore = "requires an isolated M40"]
fn fresh_kv_storage_is_ready_for_first_decode() -> Result<()> {
    const KV_HEADS: u32 = 2;
    const Q_HEADS: u32 = 4;
    const RECENT: u32 = 4096;
    const BLOCK: u32 = 32;
    const TOP: u32 = 8;
    let ctx = CudaContext::new_m40()?;
    for width in [64, 128] {
        let kv_elements = (KV_HEADS * width) as usize;
        let q_elements = (Q_HEADS * width) as usize;
        let keys = upload(&ctx, &vec![0.25; kv_elements], "kv-ready:k")?;
        let values = upload(&ctx, &vec![1.5; kv_elements], "kv-ready:v")?;
        let query = upload(&ctx, &vec![0.0; q_elements], "kv-ready:q")?;
        let output = DeviceBuffer::new_tagged(&ctx, q_elements * 4, "kv-ready:out")?;
        let mut cases = vec![(8192, None), (65536, None)];
        cases.push((8192, Some(ExactOldBacking::Fp16KQ4V)));
        if width == 64 {
            cases.extend([
                (8192, Some(ExactOldBacking::Dense)),
                (8192, Some(ExactOldBacking::Q8)),
            ]);
        }
        for (capacity, backing) in cases {
            for repeat in 0..4 {
                let cache = match backing {
                    None => KVCache::new_with_context(&ctx, capacity, 2, KV_HEADS, width)?,
                    Some(backing) => KVCache::new_compressed_with_context(
                        &ctx,
                        capacity,
                        2,
                        KV_HEADS,
                        width,
                        RECENT,
                        BLOCK,
                        TOP,
                        2,
                        KvRepresentativePolicy::Last,
                        backing,
                    )?,
                };
                unsafe {
                    cache.append_token_f32_rope_k_at_async(
                        &ctx,
                        0,
                        keys.as_ptr(),
                        values.as_ptr(),
                        0,
                        0,
                        10000.0,
                        1.0,
                    )?;
                    match backing {
                        Some(ExactOldBacking::Fp16KQ4V) => cache
                            .attention_last_token_f32_gqa_block_select_exact_fp16_k_q4_v_old_direct_async(
                                &ctx, 0, query.as_ptr(), Q_HEADS, 1, RECENT, BLOCK, TOP, output.as_mut_ptr(),
                            )?,
                        Some(_) => cache.attention_last_token_f32_gqa_compressed_recent_only_async(
                            &ctx, 0, query.as_ptr(), Q_HEADS, 1, output.as_mut_ptr(),
                        )?,
                        None => cache.attention_last_token_f32_gqa_async(
                            &ctx, 0, query.as_ptr(), Q_HEADS, 1, output.as_mut_ptr(),
                        )?,
                    }
                }
                ctx.synchronize_stream(CudaStream::Decode)?;
                let mut actual = vec![f32::NAN; q_elements];
                unsafe {
                    ctx.memcpy_d2h(
                        actual.as_mut_ptr().cast(),
                        output.as_ptr(),
                        size_of_val(actual.as_slice()),
                    )?;
                }
                if let Some(index) = actual.iter().position(|&v| v != 1.5) {
                    anyhow::bail!(
                        "first attention read {} at index {index}, expected 1.5, width={width} capacity={capacity} backing={backing:?} repeat={repeat}",
                        actual[index]
                    );
                }
                if backing.is_none() {
                    let mut got_k = vec![0u16; kv_elements];
                    let mut got_v = vec![0u16; kv_elements];
                    let rc = unsafe {
                        ffi_debug_read_kv_token(
                            &ctx,
                            &cache,
                            0,
                            0,
                            got_k.as_mut_ptr().cast(),
                            got_v.as_mut_ptr().cast(),
                        )
                    };
                    assert_eq!(rc, 0);
                    ensure!(
                        got_k
                            .iter()
                            .all(|&bits| bits == f16::from_f32(0.25).to_bits()),
                        "first dense K changed after append, width={width} capacity={capacity} repeat={repeat}"
                    );
                    ensure!(
                        got_v
                            .iter()
                            .all(|&bits| bits == f16::from_f32(1.5).to_bits()),
                        "first dense V changed after append, width={width} capacity={capacity} repeat={repeat}"
                    );
                } else {
                    let state = cache.debug_compressed_snapshot(&ctx, 0)?;
                    assert_eq!(state.seq_len, 1);
                    assert_eq!(cache.debug_compressed_snapshot(&ctx, 1)?.seq_len, 0);
                    assert!(state.block_counts.iter().all(|&count| count == 0));
                    assert!(state.rep_positions.iter().all(|&pos| pos == u32::MAX));
                    for (buf, first) in [(state.recent_k_f16, 0.25), (state.recent_v_f16, 1.5)] {
                        assert!(buf[..kv_elements]
                            .iter()
                            .all(|&v| v == f16::from_f32(first).to_bits()));
                        assert!(buf[kv_elements..].iter().all(|&v| v == 0));
                    }
                }
                println!(
                    "first decode width={width} capacity={capacity} backing={backing:?} repeat={repeat}"
                );
            }
        }
    }
    Ok(())
}
