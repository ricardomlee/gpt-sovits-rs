//! The vocoder prefix makes the acoustic variant unambiguous even when
//! loading tensors without safetensors metadata (Dev and Turbo share shapes).
use crate::{Error, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum)]
#[value(rename_all = "lower")]
pub enum FlowVariant {
    V3,
    V4,
    V5Dev,
    V5Turbo,
}

impl FlowVariant {
    pub fn name(self) -> &'static str {
        match self {
            Self::V3 => "v3",
            Self::V4 => "v4",
            Self::V5Dev => "v5dev",
            Self::V5Turbo => "v5turbo",
        }
    }

    pub fn sample_rate(self) -> u32 {
        if self == Self::V3 { 24_000 } else { 48_000 }
    }

    pub fn is_v5(self) -> bool {
        matches!(self, Self::V5Dev | Self::V5Turbo)
    }

    /// Identify the bundled vocoder and check its DiT family before loading weights.
    /// VITS checkpoints have neither CFM nor a separate vocoder.
    pub fn detect<'a>(keys: impl Iterator<Item = &'a str>) -> Result<Option<Self>> {
        let keys = keys.collect::<std::collections::HashSet<_>>();
        let mut variant = None;
        for key in &keys {
            if let Some(suffix) = key.strip_prefix("vocoder.") {
                let tag = suffix.split('.').next().unwrap_or_default();
                let v = [Self::V3, Self::V4, Self::V5Dev, Self::V5Turbo]
                    .into_iter()
                    .find(|v| v.name() == tag)
                    .ok_or_else(|| {
                        Error::ModelLoadError(format!("unknown vocoder version {tag}"))
                    })?;
                if variant.replace(v).is_some_and(|previous| previous != v) {
                    return Err(Error::ModelLoadError(
                        "mixed SoVITS vocoder versions".into(),
                    ));
                }
            }
        }
        let Some(v) = variant else {
            if keys.iter().any(|k| k.starts_with("cfm.")) {
                return Err(Error::ModelLoadError("CFM checkpoint has no bundled vocoder. Reconvert the original .pth with gpt-sovits-convert sovits --vocoder <path>".into()));
            }
            return Ok(None);
        };
        let vocoder_key = if v == Self::V3 {
            "conv_pre.weight_v"
        } else {
            "conv_pre.weight"
        };
        if !keys.contains(format!("vocoder.{}.{vocoder_key}", v.name()).as_str())
            || !keys.contains("cfm.estimator.proj_out.weight")
            || keys.contains("cfm.estimator.d_embed.time_mlp.0.weight") == v.is_v5()
            || keys.contains("dec.conv_pre.weight")
        {
            return Err(Error::ModelLoadError(format!(
                "incompatible {} DiT or vocoder weights",
                v.name()
            )));
        }
        Ok(Some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recognizes_bundles_and_rejects_unpaired_or_mixed_weights() {
        let cfm = "cfm.estimator.proj_out.weight";
        let dt = "cfm.estimator.d_embed.time_mlp.0.weight";
        let turbo = "vocoder.v5turbo.conv_pre.weight";
        let dev = "vocoder.v5dev.conv_pre.weight";
        let v3 = "vocoder.v3.conv_pre.weight_v";
        let v4 = "vocoder.v4.conv_pre.weight";
        let detect = |keys: &[&str]| FlowVariant::detect(keys.iter().copied());
        assert_eq!(detect(&["dec.conv_pre.weight"]).unwrap(), None);
        assert_eq!(detect(&[cfm, dt, v3]).unwrap(), Some(FlowVariant::V3));
        assert_eq!(detect(&[cfm, dt, v4]).unwrap(), Some(FlowVariant::V4));
        assert_eq!(detect(&[cfm, dev]).unwrap(), Some(FlowVariant::V5Dev));
        assert_eq!(detect(&[cfm, turbo]).unwrap(), Some(FlowVariant::V5Turbo));
        assert!(detect(&[cfm]).is_err());
        assert!(detect(&[cfm, dt, turbo]).is_err());
        assert!(detect(&[cfm, turbo, dev]).is_err());
        assert!(detect(&[cfm, v4]).is_err());
    }
}
