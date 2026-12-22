#![cfg(all(feature = "cuda", nvcc))]

use anyhow::{ensure, Result};
use m40_llm::{cuda::CudaContext, profile};
/// Uploaded weights survive intermediate context clones and are freed/accounted
/// exactly once when the final owner drops, including across successive models.
#[test]
#[ignore = "requires Tesla M40 (sm_52) hardware"]
fn test_uploaded_weights_drop_restores_accounting_after_last_owner() -> Result<()> {
    let initial = CudaContext::total_device_bytes();
    for bytes in [16, 32] {
        let before = counts();
        let ctx = CudaContext::new(-1)?;
        let props = ctx.current_device_props()?;
        ensure!(
            props.major == 5 && props.minor == 2,
            "weight cleanup test requires sm_52"
        );
        let expected = vec![7_u8; bytes];
        let pointer = ctx.upload_weights(&expected)?;
        let owner = ctx.clone();
        drop(ctx);
        assert_eq!(CudaContext::total_device_bytes(), initial + bytes);
        let mut actual = vec![0_u8; bytes];
        unsafe {
            owner.memcpy_d2h(actual.as_mut_ptr().cast(), pointer, bytes)?;
        }
        assert_eq!(actual, expected);
        assert_eq!(counts().1 - before.1, 0);
        drop(owner);
        assert_eq!(CudaContext::total_device_bytes(), initial);
        assert_eq!(counts(), (before.0 + 1, before.1 + 1));
    }
    Ok(())
}

fn counts() -> (u64, u64) {
    profile::snapshot()
        .by_op
        .values()
        .fold((0, 0), |(a, f), op| {
            (a + op.device_allocs, f + op.device_frees)
        })
}
