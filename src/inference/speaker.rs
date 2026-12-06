//! Speaker/reference feature cache and target text preparation.

use super::Pipeline;
use super::ref_audio;
use crate::models::{BertModel, GPTModel, HubertModel, SemanticTokenizer, SvModel};
use crate::text_frontend::{ModelText, TextFrontend};
use crate::utils::load_safetensors_with_device;
use crate::{Error, InferenceOptions, Language, Result};
use candle_core::{Device, Tensor};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Cached features derived from a (reference_audio, reference_text) pair.
/// All fields are clone-cheap (Vec or Tensor with Arc-backed storage).
#[derive(Clone)]
pub(super) struct CachedSpeaker {
    /// VQ semantic tokens from HuBERT - used as GPT prefix.
    pub(super) prompt_tokens: Vec<usize>,
    /// STFT magnitude of reference audio - used for SoVITS ref_enc speaker conditioning.
    pub(super) ref_mel: Option<Tensor>,
    /// Optional v2Pro speaker-verification embedding, shape [1, 20480].
    pub(super) sv_embedding: Option<Tensor>,
    /// Phone IDs for reference text.
    pub(super) ref_phoneme_ids: Vec<usize>,
    /// BERT features aligned to reference phone level.
    pub(super) ref_bert_aligned: Option<Tensor>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct SpeakerCacheKey {
    audio: PathBuf,
    text: String,
    prompt_language: Language,
    sv_embedding: Option<PathBuf>,
}

impl SpeakerCacheKey {
    fn new(audio: &Path, text: &str, options: &InferenceOptions) -> Self {
        Self {
            audio: audio.to_owned(),
            text: text.to_owned(),
            prompt_language: options.prompt_language,
            sv_embedding: options.sv_embedding.clone(),
        }
    }
}

pub(super) struct PreparedTarget {
    pub(super) target_phoneme_ids: Vec<usize>,
    pub(super) phoneme_ids: Vec<usize>,
    pub(super) combined_bert: Option<Tensor>,
    pub(super) target_ms: u128,
    pub(super) bert_ms: u128,
}

impl Pipeline {
    fn cache_speaker(&mut self, key: SpeakerCacheKey, cached: CachedSpeaker) {
        self.ref_cache_order.retain(|candidate| candidate != &key);
        self.ref_cache.insert(key.clone(), cached);
        self.ref_cache_order.push_back(key);
        while self.ref_cache_order.len() > self.ref_cache_capacity {
            if let Some(oldest) = self.ref_cache_order.pop_front() {
                self.ref_cache.remove(&oldest);
            }
        }
    }

    fn touch_speaker_cache(&mut self, key: &SpeakerCacheKey) {
        self.ref_cache_order.retain(|candidate| candidate != key);
        self.ref_cache_order.push_back(key.clone());
    }

    /// Pre-compute and cache reference speaker features.
    /// Call once per speaker before batch inference to avoid repeated HuBERT/BERT runs.
    pub fn preload_speaker<P: AsRef<Path>>(
        &mut self,
        ref_audio: P,
        ref_text: &str,
        language: Language,
    ) -> Result<()> {
        let options = InferenceOptions {
            prompt_language: language,
            ..InferenceOptions::default()
        };
        self.preload_speaker_with_options(ref_audio, ref_text, &options)
    }

    /// Pre-compute and cache reference speaker features with full inference options.
    /// This includes v2Pro SV embeddings when configured.
    pub fn preload_speaker_with_options<P: AsRef<Path>>(
        &mut self,
        ref_audio: P,
        ref_text: &str,
        options: &InferenceOptions,
    ) -> Result<()> {
        options.validate()?;
        self.get_ref_features(ref_audio, ref_text, options)
            .map(|_| ())
    }

    /// Save computed speaker conditioning for reuse without HuBERT or reference audio.
    /// The file contains voice-derived tensors and should be treated like the reference audio.
    pub fn export_reference_features(
        &mut self,
        reference: &Path,
        transcript: &str,
        options: &InferenceOptions,
        output: &Path,
    ) -> Result<()> {
        options.validate()?;
        let reference = self.get_ref_features(reference, transcript, options)?;
        let stft = reference
            .ref_mel
            .ok_or_else(|| Error::InferenceError("Missing reference STFT".into()))?;
        let ids = |values: Vec<usize>| {
            let len = values.len();
            Tensor::from_vec(
                values.into_iter().map(|id| id as i64).collect(),
                len,
                &Device::Cpu,
            )
        };
        let mut weights = HashMap::from([
            ("prompt_tokens", ids(reference.prompt_tokens)?),
            ("prompt_phonemes", ids(reference.ref_phoneme_ids)?),
            ("reference_stft", stft),
        ]);
        weights.extend(
            reference
                .ref_bert_aligned
                .map(|tensor| ("prompt_bert", tensor)),
        );
        weights.extend(
            reference
                .sv_embedding
                .map(|tensor| ("sv_embedding", tensor)),
        );
        candle_core::safetensors::save(&weights, output)?;
        Ok(())
    }

    /// Drop all cached speaker features.
    pub fn clear_speaker_cache(&mut self) {
        self.ref_cache.clear();
        self.ref_cache_order.clear();
    }

    /// Get cached ref features (compute and cache on miss).
    pub(super) fn get_ref_features<P: AsRef<Path>>(
        &mut self,
        ref_audio: P,
        ref_text: &str,
        options: &InferenceOptions,
    ) -> Result<CachedSpeaker> {
        let key = SpeakerCacheKey::new(ref_audio.as_ref(), ref_text, options);
        if let Some(cached) = self.ref_cache.get(&key).cloned() {
            tracing::debug!("Speaker cache hit: {:?}", key.audio);
            self.touch_speaker_cache(&key);
            return Ok(cached);
        }
        tracing::debug!("Speaker cache miss: {:?}", key.audio);
        let sovits = self
            .sovits_model
            .as_ref()
            .ok_or_else(|| Error::ModelLoadError("SoVITS model not loaded".to_string()))?;
        let sr = sovits.sampling_rate();
        let n_mels = sovits.n_mels();
        let sovits_uses_sv = sovits.requires_sv_embedding();
        let cached = Self::compute_ref_features(
            &mut self.hubert_model,
            &mut self.bert_model,
            self.sv_model.as_ref(),
            &mut self.text_frontend,
            &self.semantic_tokenizer,
            self.gpt_model.as_ref(),
            ref_audio.as_ref(),
            ref_text,
            options.prompt_language,
            &self.device,
            sr,
            n_mels,
            sovits_uses_sv,
            options.sv_embedding.as_deref(),
        )?;
        self.cache_speaker(key, cached.clone());
        Ok(cached)
    }

    pub(super) fn prepare_target_features(
        text_frontend: &mut TextFrontend,
        bert_model: &mut Option<BertModel>,
        device: &Device,
        gpt: &GPTModel,
        ref_feats: &CachedSpeaker,
        text: &str,
        language: Language,
    ) -> Result<PreparedTarget> {
        let target_start = Instant::now();
        let target = text_frontend.prepare_sentence(text, language)?;
        let target_ms = target_start.elapsed().as_millis();

        let bert_start = Instant::now();
        let target_bert_aligned =
            aligned_bert(bert_model.as_mut(), gpt, &target, device, "Target")?;
        let bert_ms = bert_start.elapsed().as_millis();

        let phoneme_ids: Vec<usize> = ref_feats
            .ref_phoneme_ids
            .iter()
            .chain(&target.phones)
            .cloned()
            .collect();

        let combined_bert = match (
            ref_feats.ref_bert_aligned.as_ref(),
            target_bert_aligned.as_ref(),
        ) {
            (Some(ra), Some(ta)) => Some(Tensor::cat(&[ra, ta], 1).map_err(|e| {
                Error::InferenceError(format!("BERT reference/target concatenation failed: {e}"))
            })?),
            (None, Some(ta)) => Some(ta.pad_with_zeros(1, ref_feats.ref_phoneme_ids.len(), 0)?),
            (Some(ra), None) => Some(ra.pad_with_zeros(1, 0, target.phones.len())?),
            (None, None) => None,
        };

        Ok(PreparedTarget {
            target_phoneme_ids: target.phones,
            phoneme_ids,
            combined_bert,
            target_ms,
            bert_ms,
        })
    }

    /// Compute all features that depend only on (ref_audio, ref_text).
    #[allow(clippy::too_many_arguments)]
    fn compute_ref_features(
        hubert_model: &mut Option<HubertModel>,
        bert_model: &mut Option<BertModel>,
        sv_model: Option<&SvModel>,
        text_frontend: &mut TextFrontend,
        semantic_tokenizer: &Option<SemanticTokenizer>,
        gpt_model: Option<&GPTModel>,
        ref_audio: &Path,
        ref_text: &str,
        language: Language,
        device: &Device,
        sovits_sr: u32,
        sovits_n_mels: usize,
        sovits_uses_sv: bool,
        sv_embedding_path: Option<&Path>,
    ) -> Result<CachedSpeaker> {
        let (ref_phoneme_ids, ref_bert_aligned) = if !ref_text.is_empty() {
            let reference = text_frontend.prepare_sentence(ref_text, language)?;
            let aligned = match gpt_model {
                Some(gpt) => {
                    aligned_bert(bert_model.as_mut(), gpt, &reference, device, "Reference")?
                }
                None => None,
            };
            (reference.phones, aligned)
        } else {
            (vec![], None)
        };

        let prompt_tokens = if let Some(hubert) = hubert_model {
            let features = hubert.extract(ref_audio).map_err(|e| {
                Error::InferenceError(format!("Reference HuBERT extraction failed: {e}"))
            })?;
            let features = features.to_device(device).map_err(|e| {
                Error::InferenceError(format!("Reference HuBERT device transfer failed: {e}"))
            })?;
            tracing::info!("Extracted Hubert features: {:?}", features.dims());
            let tokenizer = semantic_tokenizer.as_ref().ok_or_else(|| {
                Error::ModelLoadError("Semantic tokenizer not loaded for HuBERT features".into())
            })?;
            let tokens = tokenizer.extract(&features.transpose(1, 2)?).map_err(|e| {
                Error::InferenceError(format!("Reference semantic token extraction failed: {e}"))
            })?;
            tracing::debug!("Prompt tokens: {}", tokens.len());
            tokens
        } else {
            vec![]
        };

        let ref_mel = ref_audio::extract_ref_mel(ref_audio, device, sovits_sr, sovits_n_mels)?;
        let sv_embedding = match sv_embedding_path {
            Some(path) => Some(load_sv_embedding(path, device)?),
            None if sovits_uses_sv => match sv_model {
                Some(sv) => {
                    let emb = sv.extract(ref_audio).map_err(|e| {
                        Error::InferenceError(format!("Reference SV extraction failed: {e}"))
                    })?;
                    let emb = emb.to_device(device).map_err(|e| {
                        Error::InferenceError(format!("Reference SV device transfer failed: {e}"))
                    })?;
                    tracing::info!(
                        "Extracted SV embedding from reference audio: {:?}",
                        emb.dims()
                    );
                    Some(emb)
                }
                None => {
                    tracing::warn!(
                        "v2Pro SoVITS model has no precomputed sv_embedding and no SV model (models/sv/sv.safetensors) is loaded; falling back to zero SV embedding"
                    );
                    None
                }
            },
            None => None,
        };

        Ok(CachedSpeaker {
            prompt_tokens,
            ref_mel,
            sv_embedding,
            ref_phoneme_ids,
            ref_bert_aligned,
        })
    }
}

fn aligned_bert(
    bert: Option<&mut BertModel>,
    gpt: &GPTModel,
    text: &ModelText,
    device: &Device,
    stage: &str,
) -> Result<Option<Tensor>> {
    if text.phones.is_empty() {
        return Ok(None);
    }
    if text.language == Language::English {
        return gpt.project_zero_bert(text.phones.len());
    }
    let Some(bert) = bert else { return Ok(None) };
    let features = bert
        .extract(&text.normalized)
        .map_err(|e| Error::InferenceError(format!("{stage} BERT extraction failed: {e}")))?;
    let features = features
        .to_device(device)
        .map_err(|e| Error::InferenceError(format!("{stage} BERT device transfer failed: {e}")))?;
    gpt.project_and_align_bert(&features, &text.word2ph, text.phones.len())
        .map(Some)
        .map_err(|e| Error::InferenceError(format!("{stage} BERT alignment failed: {e}")))
}

fn load_sv_embedding(path: &Path, device: &Device) -> Result<Tensor> {
    let weights = load_safetensors_with_device(path, device)?;
    let tensor = weights
        .get("sv_embedding")
        .or_else(|| weights.get("embedding"))
        .or_else(|| weights.values().next())
        .ok_or_else(|| {
            Error::ModelLoadError(format!(
                "SV embedding safetensors contains no tensors: {}",
                path.display()
            ))
        })?;
    match tensor.dims() {
        [20480] => Ok(tensor.unsqueeze(0)?),
        [1, 20480] => Ok(tensor.clone()),
        other => Err(Error::ModelLoadError(format!(
            "SV embedding must have shape [20480] or [1, 20480], got {:?}: {}",
            other,
            path.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    #[test]
    fn english_uses_projection_bias_without_an_encoder_on_either_side() -> Result<()> {
        let gpt = crate::models::gpt::test_model();
        let mut frontend = TextFrontend::new()?;
        for (reference, target) in [("hello", "你好"), ("你好", "hello"), ("hello", "world")] {
            let r = frontend.prepare_sentence(reference, Language::Auto)?;
            let ref_bert_aligned = aligned_bert(None, &gpt, &r, &Device::Cpu, "Reference")?;
            let ref_len = r.phones.len();
            let cached = CachedSpeaker {
                ref_phoneme_ids: r.phones,
                ref_bert_aligned,
                prompt_tokens: vec![],
                ref_mel: None,
                sv_embedding: None,
            };
            let prepared = Pipeline::prepare_target_features(
                &mut frontend,
                &mut None,
                &Device::Cpu,
                &gpt,
                &cached,
                target,
                Language::Auto,
            )?;
            let features = prepared.combined_bert.unwrap();
            assert_eq!(features.dims(), &[1, prepared.phoneme_ids.len(), 16]);
            for (i, row) in features.squeeze(0)?.to_vec2::<f32>()?.iter().enumerate() {
                let english = if i < ref_len { reference } else { target }.is_ascii();
                for (j, &value) in row.iter().enumerate() {
                    assert_eq!(value, if english { j as f32 / 16.0 } else { 0.0 });
                }
            }
        }
        Ok(())
    }

    fn cached_pipeline() -> Pipeline {
        let mut pipeline = Pipeline::new(Config::builder().with_device("cpu").build()).unwrap();
        pipeline.cache_speaker(
            SpeakerCacheKey::new(
                Path::new("missing.wav"),
                "你好",
                &InferenceOptions::default(),
            ),
            CachedSpeaker {
                prompt_tokens: vec![42],
                ref_mel: None,
                sv_embedding: None,
                ref_phoneme_ids: vec![1],
                ref_bert_aligned: None,
            },
        );
        pipeline
    }

    #[test]
    fn target_language_does_not_change_cached_reference() {
        let mut pipeline = cached_pipeline();
        let options = InferenceOptions {
            language: Language::English,
            ..Default::default()
        };
        assert_eq!(
            pipeline
                .get_ref_features("missing.wav", "你好", &options)
                .expect("changing only target language must reuse reference features")
                .prompt_tokens,
            vec![42]
        );
        pipeline
            .preload_speaker_with_options("missing.wav", "你好", &options)
            .unwrap();
    }

    #[test]
    fn reference_language_is_part_of_cache_identity() {
        let mut pipeline = cached_pipeline();
        let mut options = InferenceOptions::default();
        assert_eq!(
            pipeline
                .get_ref_features("missing.wav", "你好", &options)
                .unwrap()
                .prompt_tokens,
            vec![42]
        );
        pipeline
            .preload_speaker_with_options("missing.wav", "你好", &options)
            .unwrap();
        options.prompt_language = Language::English;
        assert!(
            pipeline
                .get_ref_features("missing.wav", "你好", &options)
                .is_err()
        );
        assert!(
            pipeline
                .preload_speaker_with_options("missing.wav", "你好", &options)
                .is_err()
        );
    }

    #[test]
    fn clearing_speakers_also_clears_recency_metadata() {
        let mut pipeline = cached_pipeline();
        pipeline.clear_speaker_cache();
        assert!(pipeline.ref_cache.is_empty());
        assert!(pipeline.ref_cache_order.is_empty());
    }

    #[test]
    fn mutable_feature_access_invalidates_speaker_features() {
        let accessors: [fn(&mut Pipeline); 3] = [
            |pipeline| {
                let _ = pipeline.bert_model();
            },
            |pipeline| {
                let _ = pipeline.hubert_model();
            },
            |pipeline| {
                let _ = pipeline.text_frontend_mut();
            },
        ];
        for access in accessors {
            let mut pipeline = cached_pipeline();
            access(&mut pipeline);
            assert!(pipeline.ref_cache.is_empty());
            assert!(pipeline.ref_cache_order.is_empty());
        }
    }

    #[test]
    fn failed_model_loads_keep_existing_reference_features() {
        let invalid = tempfile::NamedTempFile::new().unwrap();
        let loaders: [fn(&mut Pipeline, &Path) -> Result<()>; 5] = [
            |p, path| p.load_gpt(path),
            |p, path| p.load_sovits(path),
            |p, path| p.load_bert(path),
            |p, path| p.load_hubert(path),
            |p, path| p.load_semantic_tokenizer(path),
        ];
        for load in loaders {
            let mut pipeline = cached_pipeline();
            assert!(load(&mut pipeline, invalid.path()).is_err());
            assert_eq!(pipeline.ref_cache.len(), 1);
            assert_eq!(pipeline.ref_cache_order.len(), 1);
        }
    }
}
