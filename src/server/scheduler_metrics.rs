//! Optional buffered scheduler diagnostics for the fairness experiment.

use crate::decode::StoppingCriteria;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(serde::Serialize)]
pub(super) struct SchedulerMetrics {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub stop_reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_elapsed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_elapsed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_elapsed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_elapsed_ms: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_origin_unix_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampled_ids: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub prefill_chunk_positions: Vec<usize>,
}

pub(super) struct SampleClock {
    start: Instant,
    unix_ns: u64,
    samples_ms: Vec<f64>,
    prefill_chunk_positions: Vec<usize>,
}

impl SampleClock {
    pub(super) fn new() -> anyhow::Result<Self> {
        let start = Instant::now();
        let unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_nanos()
            .try_into()?;
        Ok(Self {
            start,
            unix_ns,
            samples_ms: Vec::new(),
            prefill_chunk_positions: Vec::new(),
        })
    }

    pub(super) fn record_prefill_chunk(&mut self, positions: usize) {
        self.prefill_chunk_positions.push(positions);
    }

    pub(super) fn record(&mut self) {
        self.samples_ms
            .push(self.start.elapsed().as_secs_f64() * 1000.0);
    }
}

impl SchedulerMetrics {
    pub(super) fn finish(
        prompt_tokens: usize,
        ids: &[u32],
        stopping: &StoppingCriteria,
        clock: Option<SampleClock>,
    ) -> Self {
        let length = stopping.max_tokens.is_some_and(|max| ids.len() >= max);
        let (prefill, decode, total, samples, origin, sampled_ids, prefill_chunk_positions) =
            match clock {
                None => (None, None, None, None, None, None, Vec::new()),
                Some(clock) => {
                    let first = clock.samples_ms.first().copied().unwrap_or(0.0);
                    let last = clock.samples_ms.last().copied().unwrap_or(first);
                    (
                        Some(first),
                        Some(last - first),
                        Some(clock.start.elapsed().as_secs_f64() * 1000.0),
                        Some(clock.samples_ms),
                        Some(clock.unix_ns),
                        Some(ids.to_vec()),
                        clock.prefill_chunk_positions,
                    )
                }
            };
        Self {
            prompt_tokens,
            generated_tokens: ids.len(),
            stop_reason: if length { "length" } else { "stop" },
            prefill_elapsed_ms: prefill,
            decode_elapsed_ms: decode,
            total_elapsed_ms: total,
            token_elapsed_ms: samples,
            sample_origin_unix_ns: origin,
            sampled_ids,
            prefill_chunk_positions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::SchedulerResponse;

    #[test]
    fn buffered_response_omits_disabled_diagnostics() -> anyhow::Result<()> {
        let response = SchedulerResponse {
            output: "answer".into(),
            metrics: None,
        };
        assert_eq!(
            serde_json::to_value(response)?,
            serde_json::json!({"output":"answer"})
        );
        Ok(())
    }

    #[test]
    fn sample_metadata_tracks_only_the_completed_request() -> anyhow::Result<()> {
        let mut clock = SampleClock::new()?;
        clock.record();
        clock.record();
        let stop = StoppingCriteria::with_stop_ids(Some(4), vec![2]);
        let timed = SchedulerMetrics::finish(3, &[17, 2], &stop, Some(clock));
        assert_eq!((timed.generated_tokens, timed.prompt_tokens), (2, 3));
        assert_eq!(timed.stop_reason, "stop");
        assert_eq!(timed.sampled_ids.as_deref(), Some([17, 2].as_slice()));
        let samples = timed.token_elapsed_ms.as_ref().unwrap();
        assert_eq!(samples.len(), 2);
        assert!(samples[0] >= 0.0 && samples[1] >= samples[0]);
        assert_eq!(timed.prefill_elapsed_ms, Some(samples[0]));
        assert_eq!(timed.decode_elapsed_ms, Some(samples[1] - samples[0]));
        assert!(timed.total_elapsed_ms.unwrap() >= samples[1]);
        let length = SchedulerMetrics::finish(5, &[3, 6, 7, 2], &stop, None);
        assert_eq!(
            serde_json::to_value(length)?,
            serde_json::json!({
                "prompt_tokens": 5, "generated_tokens": 4, "stop_reason": "length"
            })
        );
        Ok(())
    }
}

// Tokenize the exact input before collecting HTTP measurements.
#[cfg(test)]
#[test]
#[ignore = "requires the fairness model metadata and request files"]
fn record_fairness_prompt_ids() -> anyhow::Result<()> {
    use crate::{generate::prepare_prompt, server::GenerateRequest, tokenizer::Tokenizer};
    use std::{fs::File, path::PathBuf};
    let model = PathBuf::from(std::env::var("M40LLM_FAIRNESS_MODEL")?);
    let gguf = crate::gguf::load_gguf(&model)?;
    let tokenizer = Tokenizer::from_gguf_metadata(&gguf.metadata)?;
    for case in ["SHORT", "MEDIUM"] {
        let path = std::env::var(format!("M40LLM_FAIRNESS_{case}"))?;
        let request: GenerateRequest = serde_json::from_reader(File::open(&path)?)?;
        let (prompt, add_bos) = prepare_prompt(&tokenizer, &request.prompt, request.prompt_format);
        let ids = tokenizer.encode_with_specials(&prompt, add_bos, false)?;
        anyhow::ensure!(!ids.is_empty(), "empty {case} input");
        println!(
            "{}",
            serde_json::json!({
                "case": case.to_lowercase(), "prompt_ids": ids,
                "max_tokens": request.max_tokens, "stop_ids": tokenizer.stop_ids(),
            })
        );
    }
    Ok(())
}
