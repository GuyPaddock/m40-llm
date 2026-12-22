use super::*;

fn view() -> DeviceTensorView {
    DeviceTensorView {
        dtype: GgmlDType::Q8_0,
        shape: vec![64, 3],
        strides: vec![3, 1],
        byte_offset: 6,
        nbytes: 204,
        #[cfg(feature = "cuda")]
        dptr: std::ptr::null_mut(),
    }
}

fn source(view: &DeviceTensorView) -> Result<Q8SourceIdentity> {
    Q8SourceIdentity::new([7; 32], "blk.0.ffn_down.weight", view)
}

#[test]
fn separate_planes_reproduce_native_blocks_without_requantization() -> Result<()> {
    let identity = source(&view())?;
    let mut blob = vec![0xdd; 6];
    for (i, scale) in [0u16, 0x8000, 0x0001, 0x3c00, 0xb400, 0x7bff]
        .into_iter()
        .enumerate()
    {
        blob.extend(scale.to_le_bytes());
        blob.extend((0..32).map(|d| (i * 73 + 128 + d * 17) as u8));
    }
    blob.extend([0xee; 8]);
    let weight = identity.pack(&blob)?;
    assert_eq!(weight.source, identity);
    assert_eq!(weight.scales.len(), 12);
    assert_eq!(weight.values.len(), 192);
    assert_eq!(
        identity.resident_bytes(),
        weight.scales.len() + weight.values.len()
    );
    for block in 0..6 {
        let offset = 6 + block * 34;
        assert_eq!(
            &weight.scales[2 * block..2 * block + 2],
            &blob[offset..offset + 2]
        );
        assert_eq!(
            &weight.values[32 * block..32 * block + 32],
            &blob[offset + 2..offset + 34]
        );
    }
    assert!(identity.pack(&blob[..209]).is_err());
    Ok(())
}

#[test]
fn identity_separates_equal_sized_sources() -> Result<()> {
    let a = source(&view())?;
    assert_ne!(
        a,
        Q8SourceIdentity::new([9; 32], "blk.0.ffn_down.weight", &view())?
    );
    assert_ne!(
        a,
        Q8SourceIdentity::new([7; 32], "blk.1.ffn_down.weight", &view())?
    );
    assert_ne!(
        a,
        source(&DeviceTensorView {
            byte_offset: 8,
            ..view()
        })?
    );
    assert_ne!(
        a,
        source(&DeviceTensorView {
            shape: vec![32, 6],
            strides: vec![6, 1],
            ..view()
        })?
    );
    Ok(())
}

#[test]
fn invalid_execution_views_fail_before_packing() {
    for broken in [
        DeviceTensorView {
            dtype: GgmlDType::F16,
            ..view()
        },
        DeviceTensorView {
            shape: vec![64],
            ..view()
        },
        DeviceTensorView {
            shape: vec![32, 3, 2],
            ..view()
        },
        DeviceTensorView {
            shape: vec![0, 3],
            ..view()
        },
        DeviceTensorView {
            shape: vec![63, 3],
            ..view()
        },
        DeviceTensorView {
            shape: vec![1 << 32, 3],
            ..view()
        },
        DeviceTensorView {
            strides: vec![64, 1],
            ..view()
        },
        DeviceTensorView {
            nbytes: 203,
            ..view()
        },
        DeviceTensorView {
            nbytes: 205,
            ..view()
        },
        DeviceTensorView {
            byte_offset: 3,
            ..view()
        },
        DeviceTensorView {
            byte_offset: u64::MAX - 1,
            ..view()
        },
    ] {
        assert!(source(&broken).is_err());
    }
    assert!(Q8SourceIdentity::new([7; 32], " ", &view()).is_err());
}
