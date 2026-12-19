use anyhow::{ensure, Context, Result};

/// The budget covers the extra device planes. It does not include the
/// original GGUF upload, model workspace or KV allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::infer) struct Preparation {
    pub(super) budget: usize,
}

impl Preparation {
    pub(in crate::infer) fn from_env() -> Result<Option<Self>> {
        fn read(key: &str) -> Result<Option<String>> {
            std::env::var_os(key)
                .map(|value| {
                    value
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("{key} must be UTF-8"))
                })
                .transpose()
        }
        let mode = read("M40LLM_Q8_EXECUTION_WEIGHTS")?.unwrap_or_else(|| "off".into());
        if matches!(mode.as_str(), "off" | "0") {
            return Ok(None);
        }
        ensure!(
            mode == "split",
            "M40LLM_Q8_EXECUTION_WEIGHTS must be off or split"
        );
        let families = read("M40LLM_Q8_EXECUTION_FAMILIES")?;
        let budget = read("M40LLM_Q8_EXECUTION_BUDGET_MB")?;
        Ok(Some(Self::parse(
            families.as_deref().unwrap_or("all"),
            budget.as_deref().unwrap_or("6144"),
        )?))
    }

    fn parse(families: &str, mib: &str) -> Result<Self> {
        let budget = mib
            .parse::<usize>()
            .context("invalid Q8 preparation budget in MiB")?
            .checked_mul(1024 * 1024)
            .context("Q8 preparation budget overflow")?;
        ensure!(
            matches!(families.trim(), "down" | "all"),
            "unsupported Q8 execution selection {families:?}, expected down or all"
        );
        Ok(Self { budget })
    }

    pub(super) fn admit(self, mut sizes: impl Iterator<Item = usize>) -> Result<usize> {
        let total = sizes
            .try_fold(0usize, usize::checked_add)
            .context("Q8 preparation size overflow")?;
        ensure!(total > 0, "no selected Q8_0 projections");
        ensure!(
            total <= self.budget,
            "Q8 preparation needs {total} bytes, budget is {}",
            self.budget
        );
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_counts_each_selected_qwen_plane_once() -> Result<()> {
        for families in ["down", "all"] {
            let config = Preparation::parse(families, "823")?;
            let sizes = || std::iter::repeat_n(11008 * 2048 / 32 * 34, 36);
            let bytes = config.admit(sizes())?;
            assert_eq!(bytes, 862322688);
            let rejected = Preparation::parse(families, "822")?;
            assert!(rejected.admit(sizes()).is_err());
            assert_eq!(Preparation { budget: bytes }.admit(sizes())?, bytes);
        }
        Ok(())
    }

    #[test]
    fn invalid_selections_fail_before_allocation() -> Result<()> {
        for bad in [
            "",
            "down,",
            "down, down",
            "vocabulary",
            "down,vocabulary",
            "all,down",
            "qkv",
            "gate-up",
        ] {
            assert!(Preparation::parse(bad, "1").is_err());
        }
        for bad in ["-1", "1.5", &usize::MAX.to_string()] {
            assert!(Preparation::parse("all", bad).is_err());
        }
        let config = Preparation::parse("all", "1")?;
        assert!(config.admit([usize::MAX, 1].into_iter()).is_err());
        assert!(config.admit(std::iter::empty()).is_err());
        Ok(())
    }
}
