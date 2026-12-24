//! Convert a complete CFM model or merge an upstream PEFT export before
//! bundling the matching vocoder. Never infer the variant from the file name.
use super::{SovitsOptions, read_state_dict, sha256};
use anyhow::{Context, Result, bail, ensure};
use candle_core::Tensor;
use gpt_sovits_rs::config::FlowVariant::{self, *};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub(super) fn model_digest(version: FlowVariant) -> &'static str {
    match version {
        V3 => "f33abb1920076d988e1711d5f41b5c9c6d7f92575b4acf0ad4fae6a4ebf0cf19",
        V4 => "906fe22f48c3e037a389df291d4d32a9414e15dbb8f9628643e83aaced109ea4",
        V5Dev => "16c11fc588a9229a479316a11fc0f518087e79773f5271666a90b39d50460407",
        V5Turbo => "287b32a06b7d486f5303ec520468b0728fb01aac8b0f5d86fd5455c9a1d3e022",
    }
}

pub(super) fn vocoder_digest(version: FlowVariant) -> &'static str {
    match version {
        V3 => "6f9c5715550c9d0f11159ceb8935638da5aeb19e27d1e63677632df095e376f5",
        V4 => "4d611913df7b12d49e8976c944558d2d096816365edfc6c35a9e85b67dd14ed9",
        V5Dev | V5Turbo => "b7543c83222aa2105bb4efb56845086bc5f2eeba61243d723ffa062052b3221f",
    }
}

fn find_vocoder(base: &Path, v: FlowVariant) -> PathBuf {
    if v != V3 {
        return base.with_file_name("vocoder.pth");
    }
    let file = base.with_file_name("bigvgan_generator.pt");
    if file.is_file() {
        return file;
    }
    base.with_file_name("models--nvidia--bigvgan_v2_24khz_100band_256x")
        .join("bigvgan_generator.pt")
}

pub(super) fn bundle(
    input: &Path,
    header: [u8; 2],
    weights: &mut Vec<(String, Tensor)>,
    options: &SovitsOptions,
) -> Result<Option<FlowVariant>> {
    let adapter = match &header {
        b"03" => Some(V3),
        b"04" => Some(V4),
        b"07" => Some(V5Dev),
        b"08" => Some(V5Turbo),
        _ => None,
    };
    let has_adapter = weights.iter().any(|(k, _)| k.contains(".lora_"));
    ensure!(
        has_adapter == adapter.is_some(),
        "expected an upstream LoRA .pth with matching version header and adapter weights"
    );
    let base = match (adapter, options.base_sovits.as_deref()) {
        (Some(_), Some(base)) => base,
        (Some(v), None) => bail!("{} LoRA needs --base-sovits <official .pth>", v.name()),
        (None, Some(_)) => bail!("--base-sovits only applies to upstream LoRA checkpoints"),
        (None, None) => input,
    };
    if !weights.iter().any(|(k, _)| k.starts_with("cfm.")) {
        ensure!(
            options.vocoder.is_none() && options.sovits_version.is_none() && header != *b"02",
            "expected a complete v3/v4/v5 CFM checkpoint"
        );
        return Ok(None);
    }

    let digest = sha256(base)?;
    let known = [V3, V4, V5Dev, V5Turbo]
        .into_iter()
        .find(|&v| model_digest(v) == digest);
    if let Some(tag) = adapter {
        ensure!(
            known == Some(tag),
            "{} adapter requires its matching official --base-sovits",
            tag.name()
        );
        let original = read_state_dict(base, &["weight"])?;
        *weights = merge_lora(original, std::mem::take(weights))?;
    }
    let v = known
        .or((header == *b"02").then_some(V3))
        .or(options.sovits_version)
        .context("unknown CFM model. Specify --sovits-version v3, v4, v5dev or v5turbo for a full fine-tune")?;
    ensure!(
        options
            .sovits_version
            .is_none_or(|requested| requested == v),
        "--sovits-version does not match the {} checkpoint",
        v.name()
    );
    ensure!(
        !weights.iter().any(|(key, _)| key.starts_with("vocoder.")),
        "expected a raw SoVITS checkpoint"
    );
    let vocoder = options
        .vocoder
        .clone()
        .unwrap_or_else(|| find_vocoder(base, v));
    let digest = sha256(&vocoder)
        .with_context(|| format!("{} needs a matching --vocoder <path>", v.name()))?;
    ensure!(
        digest == vocoder_digest(v),
        "wrong vocoder for {}. Check --vocoder {}",
        v.name(),
        vocoder.display()
    );
    let generator = read_state_dict(&vocoder, if v == V3 { &["generator"] } else { &[""] })?;
    weights.extend(
        generator
            .into_iter()
            .map(|(key, t)| (format!("vocoder.{}.{key}", v.name()), t)),
    );
    FlowVariant::detect(weights.iter().map(|(key, _)| key.as_str()))?;
    println!(
        "Bundled {} with {} ({} Hz)",
        v.name(),
        vocoder.display(),
        v.sample_rate()
    );
    Ok(Some(v))
}

// The upstream trainer uses lora_alpha == rank, so the multiplier is one.
// Non-LoRA trainable parameters (e.g. the bridge) replace their base values.
fn merge_lora(
    base: Vec<(String, Tensor)>,
    update: Vec<(String, Tensor)>,
) -> Result<Vec<(String, Tensor)>> {
    let mut result: HashMap<_, _> = base.into_iter().collect();
    let mut adapters = HashMap::new();
    for (key, value) in update {
        let key = key
            .replacen("cfm.base_model.model.", "cfm.", 1)
            .replace(".base_layer.", ".");
        if key.contains(".lora_") {
            adapters.insert(key, value);
        } else {
            let old = result
                .get_mut(&key)
                .with_context(|| format!("unknown fine-tuned parameter {key}"))?;
            ensure!(old.dims() == value.dims(), "shape mismatch for {key}");
            *old = value;
        }
    }
    let mut merged = 0;
    for (key, a) in &adapters {
        let Some(prefix) = key.strip_suffix(".lora_A.default.weight") else {
            continue;
        };
        let b = adapters
            .get(&format!("{prefix}.lora_B.default.weight"))
            .with_context(|| format!("missing LoRA B for {prefix}"))?;
        let w = result
            .get_mut(&format!("{prefix}.weight"))
            .with_context(|| format!("unknown LoRA target {prefix}"))?;
        *w = w.add(&b.matmul(a)?)?;
        merged += 1;
    }
    ensure!(
        merged > 0 && merged * 2 == adapters.len(),
        "incomplete or unsupported LoRA weights"
    );
    Ok(result.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    #[test]
    fn merges_upstream_lora_and_trainable_parameters() -> Result<()> {
        let d = &Device::Cpu;
        let base = || {
            vec![
                (
                    "cfm.estimator.attn.to_q.weight".into(),
                    Tensor::new(&[[1f32, 0.], [0., 1.]], d).unwrap(),
                ),
                ("bridge.0.bias".into(), Tensor::new(&[0f32], d).unwrap()),
            ]
        };
        let mut update = vec![
            ("bridge.0.bias".into(), Tensor::new(&[7f32], d)?),
            (
                "cfm.base_model.model.estimator.attn.to_q.lora_A.default.weight".into(),
                Tensor::new(&[[2f32, 3.]], d)?,
            ),
        ];
        assert!(merge_lora(base(), update.clone()).is_err());
        update.push((
            "cfm.base_model.model.estimator.attn.to_q.lora_B.default.weight".into(),
            Tensor::new(&[[1f32], [2.]], d)?,
        ));
        let merged: HashMap<_, _> = merge_lora(base(), update)?.into_iter().collect();
        assert_eq!(
            merged["cfm.estimator.attn.to_q.weight"].to_vec2::<f32>()?,
            [[3., 3.], [4., 7.]]
        );
        assert_eq!(merged["bridge.0.bias"].to_vec1::<f32>()?, [7.]);
        Ok(())
    }
}
