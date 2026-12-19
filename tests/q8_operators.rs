#![cfg(all(feature = "cuda", nvcc))]

// Phase D. Same live allocations and inputs in both arms. Only the
// model-local dispatch map changes. Never swap it with work in flight.
use anyhow::{ensure, Context, Result};
use m40_llm::cuda::{CudaContext, CudaStream, DeviceBuffer};
use m40_llm::gguf;
use m40_llm::infer::{LoadedModel, Q8ExecutionCache, StandardLayerWeights};
use m40_llm::profile;
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum Op {
    Down,
    Ffn,
    Head,
}

struct Fixture {
    layer: StandardLayerWeights,
    head: *const std::ffi::c_void,
    input: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    hidden: DeviceBuffer,
    out: DeviceBuffer,
}
const D: usize = 2048;
const H: usize = 11008;
const V: usize = 151936;
impl Fixture {
    fn new(model: &LoadedModel) -> Result<Self> {
        let ctx = &model.cuda;
        let layer = model.map_standard_layer(0)?;
        let (_, head, d, v, _) = model.map_lm_head()?;
        ensure!((d, v, layer.d_model, layer.hidden_dim) == (D, V, D, H));
        let floats = |n| DeviceBuffer::new_tagged(ctx, n * 4, "operator");
        let input = floats(H)?;
        let values: Vec<_> = (0..H)
            .map(|i| ((i * 37 % 379) as f32 - 189.0) / 137.0)
            .collect();
        unsafe {
            ctx.memcpy_h2d(input.as_mut_ptr(), values.as_ptr().cast(), input.bytes())?;
        }
        Ok(Self {
            layer,
            head: head.dptr,
            input,
            gate: floats(H)?,
            up: floats(H)?,
            hidden: floats(H)?,
            out: floats(V)?,
        })
    }

    fn enqueue(&self, model: &LoadedModel, op: Op) -> Result<()> {
        let ctx = &model.cuda;
        let input = self.input.as_ptr();
        let output = self.out.as_mut_ptr();
        let d = D as i32;
        let h = H as i32;
        // All views and distinct buffers belong to the active model and
        // remain live until the final prefill event completes.
        unsafe {
            if matches!(op, Op::Head) {
                return model
                    .matmul_f32xf16_gguf_f32_async(input, self.head, output, 1, V as i32, d);
            }
            let x = if matches!(op, Op::Ffn) {
                model.mlp_gates_f32xf16_gguf_f32_async(
                    input,
                    1,
                    d,
                    self.layer.w_gate.dptr,
                    self.layer.w_up.dptr,
                    h,
                    self.gate.as_mut_ptr(),
                    self.up.as_mut_ptr(),
                )?;
                ctx.stream_wait_for_stream(
                    CudaStream::Decode,
                    CudaStream::Prefill,
                    "mlp_gate_up_to_swiglu",
                )?;
                ctx.swiglu_f32_async(
                    self.gate.as_ptr(),
                    self.up.as_ptr(),
                    self.hidden.as_mut_ptr(),
                    H,
                )?;
                ctx.stream_wait_for_stream(
                    CudaStream::Prefill,
                    CudaStream::Decode,
                    "swiglu_to_mlp_down",
                )?;
                self.hidden.as_ptr()
            } else {
                input
            };
            model.mlp_down_proj_f32xf16_gguf_f32_async(x, 1, h, self.layer.w_down.dptr, d, output)
        }
    }

    fn result(&self, model: &LoadedModel, op: Op) -> Result<Vec<u32>> {
        let mut bits = vec![0u32; if matches!(op, Op::Head) { V } else { D }];
        unsafe {
            model
                .cuda
                .memcpy_d2h(bits.as_mut_ptr().cast(), self.out.as_ptr(), bits.len() * 4)?;
        }
        ensure!(bits.iter().all(|&b| f32::from_bits(b).is_finite()));
        Ok(bits)
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
fn noisy(v: &[f64]) -> bool {
    let m = median(v.to_vec());
    median(v.iter().map(|&x| (x - m).abs()).collect()) > 0.05 * m
}

fn compare(model: &mut LoadedModel, f: &Fixture, op: Op) -> Result<()> {
    let mut other = Q8ExecutionCache::default();
    let mut select = |model: &mut LoadedModel, prepared: bool| {
        if (model.q8_execution.stats().tensors > 0) != prepared {
            std::mem::swap(&mut model.q8_execution, &mut other);
        }
    };
    let start = model.cuda.create_event()?;
    let end = model.cuda.create_event()?;
    let mut reference = None;
    let mut times: [Vec<f64>; 4] = Default::default();
    const CALLS: u64 = 32;
    for trial in -2i32..10 {
        for arm in [
            trial.rem_euclid(2) as usize,
            1 - trial.rem_euclid(2) as usize,
        ] {
            select(model, arm == 1);
            let repeats = if trial < 0 { 1 } else { CALLS };
            profile::reset();
            let before = Instant::now();
            start.record(CudaStream::Prefill)?;
            for _ in 0..repeats {
                f.enqueue(model, op)?;
            }
            end.record(CudaStream::Prefill)?;
            let submit = before.elapsed().as_secs_f64();
            let event = start.elapsed_sync(&end, "q8_operator")?;
            let wall = before.elapsed().as_secs_f64();
            let ops = profile::snapshot().by_op;
            let launches = |name| ops.get(name).map_or(0, |o| o.launches);
            assert_eq!(launches("q8_split_row"), arm as u64 * repeats);
            let native = if matches!(op, Op::Ffn) { 3 } else { 1 };
            assert_eq!(
                launches("gemm_f32xq8_0_gguf_f32"),
                (native - arm as u64) * repeats
            );
            let output = f.result(model, op)?;
            if let Some(expected) = &reference {
                ensure!(&output == expected, "{op:?} mismatch");
            } else {
                reference = Some(output);
            }
            let event_us = f64::from(event) * 1000. / repeats as f64;
            let wall_us = wall * 1e6 / repeats as f64;
            ensure!(wall_us > 0. && event_us > 0.);
            if trial >= 0 {
                times[arm].push(event_us);
                times[2 + arm].push(wall_us);
            }
            eprintln!(
                "{}",
                json!({"op":format!("{op:?}"),"trial":trial,"arm":arm,"calls":repeats,"event_us":event_us,"wall_us":wall_us,"submit_us":submit*1e6/repeats as f64,"bits":reference.as_ref().unwrap().len(),"op_counts":format!("{ops:?}")})
            );
        }
        if trial == 4 && !times.iter().any(|v| noisy(v)) {
            break;
        }
    }
    select(model, true);
    Ok(())
}

#[test]
#[ignore = "Phase D operator study on isolated M40"]
fn q8_operator_pairs() -> Result<()> {
    ensure!(!cfg!(debug_assertions));
    let path = PathBuf::from(
        std::env::var_os("M40LLM_Q8_GENERATION_MODEL").context("pinned GGUF required")?,
    );
    let before = CudaContext::total_device_bytes();
    let mut model = LoadedModel::from_gguf(gguf::load_gguf(&path)?, std::fs::read(&path)?, -1)?;
    let f = Fixture::new(&model)?;
    eprintln!(
        "{}",
        json!({"preparation":model.q8_execution.stats(),"tracked":CudaContext::total_device_bytes()})
    );
    match model.q8_execution.stats().tensors {
        36 => {
            compare(&mut model, &f, Op::Down)?;
            compare(&mut model, &f, Op::Ffn)?;
        }
        1 => compare(&mut model, &f, Op::Head)?,
        _ => anyhow::bail!("select down or vocabulary only"),
    }
    drop(f);
    drop(model);
    assert_eq!(CudaContext::total_device_bytes(), before);
    Ok(())
}
