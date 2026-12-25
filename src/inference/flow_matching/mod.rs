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
    SpectrogramExtractor, StateDict,
    sampling::SamplingRng,
    weights::{extract_prefix, token_ids_row},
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
    // At most one voice per loaded model, independent of the speaker LRU size.
    pub(super) turbo_reference: Option<(candle_core::TensorId, Vec<dit::ReferenceKv>)>,
    weights: StateDict,
    schedules: dit::Schedules,
    pub(super) fast_sampling: bool,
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
    pub(super) fn load(s: &mut StateDict, device: &Device, version: FlowVariant) -> Result<Self> {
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
        if device.is_cuda() {
            dit::prepare_projections(s)?;
        }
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
        let mut weights = StateDict::new(weights);
        let schedules = dit::Schedules::new(&mut weights, version)?;
        Ok(Self {
            version,
            rng: SamplingRng::default(),
            turbo_reference: None,
            weights,
            schedules,
            fast_sampling: false,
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
        let code_ids = token_ids_row(codes, self.quantizer.vocab_size(), "semantic", d)?;
        let phone_ids = token_ids_row(phones, self.encoder.text_vocab_size(), "text", d)?;
        let z = nearest_upsample_2x(&self.quantizer.decode(&code_ids)?)?;
        let (h, _, _, _) = self.encoder.forward(
            &z,
            &[(codes.len() * 2) as i64],
            &phone_ids,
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
        &mut self,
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
        &mut self,
        reference: &Prompt,
        target: &Tensor,
        cancel: Option<&CancelToken>,
    ) -> Result<Tensor> {
        let s = &self.weights;
        let mut prompt = reference.mel.clone();
        let mut features = reference.features.clone();
        let prompt_len = prompt.dim(0)?;
        let max_chunk = chunk_length(self.version, prompt_len);
        let schedule = self.schedules.select(self.fast_sampling);
        let cache = if self.fast_sampling && self.version == V5Turbo && prompt_len > dit::RADIUS {
            // CachedSpeaker clones share the mel tensor. A rebuilt prompt gets a new id.
            let id = reference.mel.id();
            if self
                .turbo_reference
                .as_ref()
                .is_none_or(|(source, _)| *source != id)
            {
                self.turbo_reference = None;
                let kv = dit::Condition::reference_kv(s, &features, &prompt, schedule, cancel)?;
                self.turbo_reference = Some((id, kv));
            }
            self.turbo_reference.as_ref()
        } else {
            None
        };
        let steps = schedule.len();
        let dt = 1. / steps as f32;
        let mut parts = Vec::new();
        for start in (0..target.dim(0)?).step_by(max_chunk) {
            check_cancelled(cancel)?;
            let len = prompt.dim(0)?;
            let count = max_chunk.min(target.dim(0)? - start);
            let part = target.narrow(0, start, count)?;
            let mu = Tensor::cat(&[&features, &part], 0)?;
            let mut condition = dit::Condition::new(s, &mu, &prompt)?;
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
            let retained = reusable_frames(len, start > 0);
            for (i, step) in schedule.iter().enumerate() {
                check_cancelled(cancel)?;
                let kv = cache.map(|(_, steps)| (&steps[i], retained));
                let v = condition.predict(s, &x, step, self.version == V5Dev, kv, cancel)?;
                x = x.add(&v.affine(dt as f64, 0.)?)?;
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

const V5_TAIL: usize = 32;

// Always refresh the convolution seam and any speech from the previous chunk.
fn reusable_frames(len: usize, rolled: bool) -> usize {
    len.saturating_sub(dit::RADIUS + if rolled { V5_TAIL } else { 0 })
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
    let tail = tail.min(V5_TAIL);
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
    fn turbo_cache_excludes_the_seam_and_rolled_speech() {
        assert_eq!(reusable_frames(500, false), 470);
        assert_eq!(reusable_frames(500, true), 438);
        assert_eq!(reusable_frames(30, false), 0);
        assert_eq!(reusable_frames(31, false), 1);
        assert_eq!(reusable_frames(31, true), 0);
        assert_eq!(reusable_frames(62, true), 0);
        assert_eq!(reusable_frames(63, true), 1);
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
