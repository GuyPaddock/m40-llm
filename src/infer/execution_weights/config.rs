use anyhow::{ensure, Context, Result};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Joint {
    #[default]
    Native,
    Only,
    RetainSplit,
}

impl Joint {
    fn parse(kernel: Option<&str>, ownership: Option<&str>) -> Result<Self> {
        match (kernel.unwrap_or("native"), ownership) {
            ("native", None) => Ok(Self::Native),
            ("joint-shared-scales-128", None | Some("joint-only")) => Ok(Self::Only),
            ("joint-shared-scales-128", Some("retain-split")) => Ok(Self::RetainSplit),
            _ => anyhow::bail!(
                "invalid M40LLM_Q8_FFN_KERNEL and M40LLM_Q8_FFN_OWNERSHIP combination"
            ),
        }
    }
}

/// The budget covers the extra device planes. It does not include the
/// original GGUF upload, model workspace or KV allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::infer) struct Preparation {
    pub(super) budget: usize,
    pub(super) joint: Joint,
    pub(in crate::infer) packed: bool,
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
        let joint = Joint::parse(
            read("M40LLM_Q8_FFN_KERNEL")?.as_deref(),
            read("M40LLM_Q8_FFN_OWNERSHIP")?.as_deref(),
        )?;
        let packed = Self::packed_mode(read("M40LLM_Q8_ATTN_PROJECTIONS")?.as_deref())?;
        let mode = read("M40LLM_Q8_EXECUTION_WEIGHTS")?.unwrap_or_else(|| "off".into());
        if matches!(mode.as_str(), "off" | "0") {
            ensure!(
                joint == Joint::Native && !packed,
                "experimental Q8 requires split preparation"
            );
            return Ok(None);
        }
        ensure!(
            mode == "split",
            "M40LLM_Q8_EXECUTION_WEIGHTS must be off or split"
        );
        let families = read("M40LLM_Q8_EXECUTION_FAMILIES")?;
        let budget = read("M40LLM_Q8_EXECUTION_BUDGET_MB")?;
        let mut config = Self::parse(
            families.as_deref().unwrap_or("all"),
            budget.as_deref().unwrap_or("6144"),
        )?;
        config.joint = joint;
        config.packed = packed;
        Ok(Some(config))
    }

    fn packed_mode(mode: Option<&str>) -> Result<bool> {
        match mode {
            None | Some("native") => Ok(false),
            Some("packed-blocks") => Ok(true),
            _ => anyhow::bail!("M40LLM_Q8_ATTN_PROJECTIONS must be native or packed-blocks"),
        }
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
        Ok(Self::down(budget))
    }

    pub(in crate::infer) fn down(budget: usize) -> Self {
        Self {
            budget,
            joint: Joint::Native,
            packed: false,
        }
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
    fn packed_requires_explicit_selection() -> Result<()> {
        assert!(!Preparation::packed_mode(None)?);
        assert!(!Preparation::packed_mode(Some("native"))?);
        assert!(Preparation::packed_mode(Some("packed-blocks"))?);
        assert!(Preparation::packed_mode(Some("packed-warp-256")).is_err());
        Ok(())
    }

    #[test]
    fn ownership_requires_the_joint_kernel() -> Result<()> {
        let kernel = Some("joint-shared-scales-128");
        assert_eq!(Joint::parse(None, None)?, Joint::Native);
        assert_eq!(Joint::parse(kernel, None)?, Joint::Only);
        assert_eq!(
            Joint::parse(kernel, Some("retain-split"))?,
            Joint::RetainSplit
        );
        assert_eq!(Joint::parse(kernel, Some("joint-only"))?, Joint::Only);
        assert!(Joint::parse(None, Some("joint-only")).is_err());
        assert!(Joint::parse(Some("unknown"), None).is_err());
        assert!(Joint::parse(kernel, Some("unknown")).is_err());
        Ok(())
    }
    #[test]
    fn budget_counts_each_selected_qwen_plane_once() -> Result<()> {
        for families in ["down", "all"] {
            let config = Preparation::parse(families, "823")?;
            let sizes = || std::iter::repeat_n(11008 * 2048 / 32 * 34, 36);
            let bytes = config.admit(sizes())?;
            assert_eq!(bytes, 862322688);
            let rejected = Preparation::parse(families, "822")?;
            assert!(rejected.admit(sizes()).is_err());
            assert_eq!(Preparation::down(bytes).admit(sizes())?, bytes);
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
