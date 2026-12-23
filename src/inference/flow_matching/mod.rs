//! Reference-conditioned acoustic synthesis for SoVITS v3, v4 and v5.
mod dit;
use super::ref_audio;
use crate::config::FlowVariant::{self, *};
use crate::models::{
    BigVGAN, SoVITSModel,
    sovits::{Quantizer, nearest_upsample_2x},
    sovits_decoder::{Decoder, leaky_relu},
    sovits_encp::EncP,
    sovits_flow::WN,
    sovits_ref_enc::RefEnc,
};
use crate::utils::{
    SpectrogramExtractor, StateDict, sampling::SamplingRng, weights::extract_prefix,
};
use crate::{CancelToken, Error, Result, check_cancelled};
use candle_core::{DType, Device, Tensor};
use std::path::Path;

enum Vocoder {
    BigVgan(BigVGAN),
    HiFiGan(Decoder),
}

pub(super) struct FlowMatching {
    pub(super) version: FlowVariant,
    pub(super) rng: SamplingRng,
    weights: StateDict,
    quantizer: Quantizer,
    reference_encoder: RefEnc,
    encoder: EncP,
    wn: WN,
    vocoder: Vocoder,
}

#[derive(Clone)]
pub(super) struct Prompt {
    ge: Tensor,
    features: Tensor,
    mel: Tensor,
}

impl FlowMatching {
    pub(super) fn load(s: &StateDict, device: &Device, version: FlowVariant) -> Result<Self> {
        if let Some((key, _)) = s
            .as_hash_map()
            .iter()
            .find(|(_, t)| t.dtype() != DType::F32)
        {
            return Err(Error::ModelLoadError(format!(
                "expected F32 for bundled SoVITS tensor {key}"
            )));
        }
        dit::validate(s, version)?;
        let generator = StateDict::new(extract_prefix(
            s.as_hash_map(),
            &format!("vocoder.{}.", version.name()),
        ));
        let vocoder = if version == V3 {
            Vocoder::BigVgan(BigVGAN::from_state_dict(&generator, device)?)
        } else {
            Vocoder::HiFiGan(Decoder::from_vocoder(generator, device)?)
        };
        let weights = s
            .as_hash_map()
            .iter()
            .filter(|(key, _)| {
                key.starts_with("cfm.")
                    || key.starts_with("bridge.")
                    || key.starts_with("wns1.pre.")
                    || key.starts_with("wns1.proj.")
            })
            .map(|(k, t)| (k.clone(), t.clone()))
            .collect();
        Ok(Self {
            version,
            rng: SamplingRng::default(),
            weights: StateDict::new(weights),
            quantizer: Quantizer::new(
                768,
                1024,
                s.get("quantizer.vq.layers.0._codebook.embed")?.clone(),
            ),
            reference_encoder: RefEnc::load(s, device, DType::F32)?,
            encoder: EncP::load(s, device, 192, 6, 192, DType::F32)?,
            wn: WN::load(s, "wns1.enc", device, DType::F32)?,
            vocoder,
        })
    }

    fn features(
        &self,
        codes: &[usize],
        phones: &[usize],
        ge: &Tensor,
        speed: f32,
    ) -> Result<Tensor> {
        if codes.is_empty() || phones.is_empty() {
            return Err(Error::InferenceError(
                "CFM requires nonempty semantic tokens and phonemes".into(),
            ));
        }
        let d = ge.device();
        let ids = |values: &[usize]| {
            Tensor::from_vec(
                values.iter().map(|&x| x as i64).collect(),
                (1, values.len()),
                d,
            )
        };
        let z = nearest_upsample_2x(&self.quantizer.decode(&ids(codes)?)?)?;
        let (h, _, _, _) = self.encoder.forward(
            &z,
            &[(codes.len() * 2) as i64],
            &ids(phones)?,
            &[phones.len() as i64],
            ge,
            speed,
        )?;
        let h = leaky_relu(&dit::conv(&self.weights, "bridge.0", &h, 1)?, 0.01)?;
        let h = if self.version == V3 {
            upsample_v3(&h)?
        } else {
            nearest_upsample_2x(&h)?
        };
        // Upstream computes the WN mask from the original code count, before
        // rounding EncP's speed-adjusted length and the resampled length.
        let factor = if self.version == V3 { 3.875 } else { 4. };
        let valid =
            (codes.len() as f64 * factor / speed as f64) as usize + usize::from(speed != 1.);
        let n = h.dim(2)?;
        let mask = Tensor::ones((1, 1, n.min(valid)), DType::F32, d)?.pad_with_zeros(
            2,
            0,
            n.saturating_sub(valid),
        )?;
        let h = dit::conv(&self.weights, "wns1.pre", &h, 1)?;
        let h = self.wn.forward(&h, &mask, Some(ge))?;
        Ok(dit::conv(&self.weights, "wns1.proj", &h, 1)?
            .broadcast_mul(&mask)?
            .squeeze(0)?
            .t()?
            .contiguous()?)
    }

    pub(super) fn prepare(
        &self,
        path: &Path,
        codes: &[usize],
        phones: &[usize],
        d: &Device,
    ) -> Result<(Tensor, Prompt)> {
        if codes.is_empty() || phones.is_empty() {
            return Err(Error::ConfigError(
                "SoVITS v3/v4/v5 require HuBERT and a reference transcript".into(),
            ));
        }
        let samples = ref_audio::reference_samples(path, 32_000)?;
        let stft = SpectrogramExtractor::torch_stft(2048, 640)
            .extract_spectrogram_batched(&samples, d)?
            .narrow(1, 0, 704)?;
        let ge = self
            .reference_encoder
            .forward(&stft, &Tensor::ones((1, 1, stft.dim(2)?), DType::F32, d)?)?;
        let features = self.features(codes, phones, &ge, 1.)?;
        let (rate, samples) = if self.version == V3 {
            (24_000, ref_audio::reference_samples(path, 24_000)?)
        } else {
            (32_000, samples)
        };
        let mel = SpectrogramExtractor::flow_matching(rate)
            .extract(&samples, d)?
            .t()?
            .contiguous()?
            .affine(1. / 7., 5. / 7.)?;
        let aligned = features.dim(0)?.min(mel.dim(0)?);
        let len = aligned.min(if self.version == V3 { 468 } else { 500 });
        if len == 0 {
            return Err(Error::AudioError("empty CFM reference".into()));
        }
        Ok((
            stft,
            Prompt {
                ge,
                features: features.narrow(0, aligned - len, len)?,
                mel: mel.narrow(0, aligned - len, len)?,
            },
        ))
    }

    pub(super) fn synthesize(
        &self,
        prompt: &Prompt,
        codes: &[usize],
        phones: &[usize],
        speed: f32,
        trace_dir: Option<&Path>,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>> {
        let target = self.features(codes, phones, &prompt.ge, speed)?;
        let mel = self
            .generate(prompt, &target, cancel)?
            .affine(7., -5.)?
            .t()?
            .unsqueeze(0)?
            .contiguous()?;
        check_cancelled(cancel)?;
        let (audio, hop) = match &self.vocoder {
            Vocoder::BigVgan(m) => (m.generate_cancellable(&mel, cancel)?, 256),
            Vocoder::HiFiGan(m) => (m.forward_with_options(&mel, None, None, cancel)?, 480),
        };
        if audio.len() != target.dim(0)? * hop || !audio.iter().all(|x| x.is_finite()) {
            return Err(Error::InferenceError("invalid CFM vocoder output".into()));
        }
        if let Some(directory) = trace_dir {
            SoVITSModel::save_tokens(directory, "sovits_debug_semantic_tokens", codes)?;
            SoVITSModel::save_tokens(directory, "sovits_debug_text_tokens", phones)?;
            SoVITSModel::save_tensor(directory, "sovits_debug_dec_input", &mel)?;
            SoVITSModel::save_f32_file(directory, "sovits_debug_audio", &audio)?;
        }
        Ok(audio)
    }

    fn generate(
        &self,
        reference: &Prompt,
        target: &Tensor,
        cancel: Option<&CancelToken>,
    ) -> Result<Tensor> {
        let s = &self.weights;
        let mut prompt = reference.mel.clone();
        let mut features = reference.features.clone();
        let max_chunk = chunk_length(self.version, prompt.dim(0)?);
        let steps = if self.version == V5Turbo { 4 } else { 32 };
        let dt = 1. / steps as f32;
        let mut parts = Vec::new();
        for start in (0..target.dim(0)?).step_by(max_chunk) {
            check_cancelled(cancel)?;
            let len = prompt.dim(0)?;
            let count = max_chunk.min(target.dim(0)? - start);
            let part = target.narrow(0, start, count)?;
            let mu = Tensor::cat(&[&features, &part], 0)?;
            let condition = dit::Condition::new(s, &mu, &prompt)?;
            let noise = self.rng.normal_like(&Tensor::zeros(
                (100, len + count),
                DType::F32,
                mu.device(),
            )?)?;
            let mut x = noise
                .t()?
                .narrow(0, len, count)?
                .affine(if self.version.is_v5() { 0.875 } else { 1. }, 0.)?;
            tracing::debug!(
                "{} CFM: {len} prompt + {count} target frames, {steps} steps",
                self.version.name()
            );
            for j in 0..steps {
                check_cancelled(cancel)?;
                let time = j as f32 * dt;
                let full = x.pad_with_zeros(0, len, 0)?;
                let mut v = condition.predict(
                    s,
                    &full,
                    time,
                    (!self.version.is_v5()).then_some(dt),
                    false,
                )?;
                if self.version == V5Dev {
                    check_cancelled(cancel)?;
                    let negative = condition.predict(s, &full, time, None, true)?;
                    v = v.add(&v.sub(&negative)?.affine(1.30, 0.)?)?;
                }
                x = x.add(&v.narrow(0, len, count)?.affine(dt as f64, 0.)?)?;
            }
            if start + count < target.dim(0)? {
                features = roll(self.version, &reference.features, &part)?;
                prompt = roll(self.version, &reference.mel, &x)?;
            }
            parts.push(x);
        }
        Ok(Tensor::cat(&parts, 0)?)
    }
}

fn upsample_v3(x: &Tensor) -> Result<Tensor> {
    // PyTorch nearest with scale_factor=1.875 uses the given scale, not
    // the rounded ratio of output and input lengths.
    let indices: Vec<_> = (0..x.dim(2)? * 15 / 8)
        .map(|i| (i * 8 / 15) as u32)
        .collect();
    Ok(x.contiguous()?
        .index_select(&Tensor::new(indices.as_slice(), x.device())?, 2)?)
}

fn chunk_length(version: FlowVariant, len: usize) -> usize {
    match version {
        V3 => 934 - len,
        V4 => 1000 - len,
        V5Dev | V5Turbo => (1000 - len).min(640),
    }
}

/// V5 retains the reference prefix. V3/V4 replace the entire prompt. A
/// 468-frame v3 prompt produces at most 466 new frames on its first pass.
fn roll(version: FlowVariant, base: &Tensor, previous: &Tensor) -> Result<Tensor> {
    let len = base.dim(0)?;
    let end = previous.dim(0)?;
    let tail = len.min(end);
    if !version.is_v5() {
        return Ok(previous.narrow(0, end - tail, tail)?);
    }
    let tail = tail.min(32);
    Ok(Tensor::cat(
        &[
            base.narrow(0, 0, len - tail)?,
            previous.narrow(0, end - tail, tail)?,
        ],
        0,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v3_fractional_rate_uses_the_original_scale() -> Result<()> {
        let x = Tensor::arange(0u32, 6, &Device::Cpu)?.reshape((1, 1, 6))?;
        assert_eq!(
            upsample_v3(&x)?.flatten_all()?.to_vec1::<u32>()?,
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
        );
        Ok(())
    }
    #[test]
    fn rolling_context_follows_the_version_and_actual_chunk_length() -> Result<()> {
        let reference = Tensor::arange(0u32, 500, &Device::Cpu)?;
        let previous = Tensor::arange(500u32, 1140, &Device::Cpu)?;
        assert_eq!(chunk_length(V5Turbo, 250), 640);
        assert_eq!(chunk_length(V4, 250), 750);
        let v5 = roll(V5Dev, &reference, &previous)?.to_vec1::<u32>()?;
        assert_eq!(v5, (0..468).chain(1108..1140).collect::<Vec<_>>());
        let v4 = roll(V4, &reference, &previous)?.to_vec1::<u32>()?;
        assert_eq!(v4, (640..1140).collect::<Vec<_>>());
        let n = chunk_length(V3, 468);
        let v3 = roll(
            V3,
            &reference.narrow(0, 0, 468)?,
            &previous.narrow(0, 0, n)?,
        )?;
        assert_eq!(v3.dim(0)?, 466);
        Ok(())
    }
}
