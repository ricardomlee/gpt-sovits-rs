//! Speaker/reference feature cache and target text preparation.

use super::Pipeline;
use super::flow_matching::Prompt;
use super::ref_audio;
use crate::models::{BertModel, GPTModel};
use crate::text_frontend::{ModelSegment, ModelText, TextFrontend};
use crate::utils::load_safetensors_with_device;
use crate::{Error, InferenceOptions, Language, Result};
use candle_core::{Device, Tensor};
use std::borrow::Cow;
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
    /// Precomputed SoVITS `(ge, ge_enc)` speaker conditioning tensors.
    pub(super) sovits_conditioning: Option<(Tensor, Tensor)>,
    pub(super) flow_prompt: Option<Prompt>,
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
        self.get_ref_features_cancellable(ref_audio, ref_text, options, None)
            .map(|_| ())
    }

    /// Cancellable variant of [`Pipeline::preload_speaker_with_options`].
    pub fn preload_speaker_with_options_cancellable<P: AsRef<Path>>(
        &mut self,
        ref_audio: P,
        ref_text: &str,
        options: &InferenceOptions,
        cancel: &crate::CancelToken,
    ) -> Result<()> {
        options.validate()?;
        self.get_ref_features_cancellable(ref_audio, ref_text, options, Some(cancel))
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
        let reference = self.get_ref_features_cancellable(reference, transcript, options, None)?;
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
        if let Some(model) = &mut self.flow_matching {
            model.turbo_reference = None;
        }
        self.ref_cache.clear();
        self.ref_cache_order.clear();
    }

    /// Get cached ref features (compute and cache on miss).
    pub(super) fn get_ref_features_cancellable<P: AsRef<Path>>(
        &mut self,
        ref_audio: P,
        ref_text: &str,
        options: &InferenceOptions,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<CachedSpeaker> {
        crate::check_cancelled(cancel)?;
        let key = SpeakerCacheKey::new(ref_audio.as_ref(), ref_text, options);
        if let Some(cached) = self.ref_cache.get(&key).cloned() {
            tracing::debug!("Speaker cache hit: {:?}", key.audio);
            self.touch_speaker_cache(&key);
            return Ok(cached);
        }
        tracing::debug!("Speaker cache miss: {:?}", key.audio);
        if self.sampling_rate().is_none() {
            return Err(Error::ModelLoadError("SoVITS model not loaded".into()));
        }
        if self.flow_matching.is_some() {
            if self.hubert_model.is_none() || ref_text.trim().is_empty() {
                return Err(Error::ConfigError(
                    "SoVITS v3/v4/v5 require HuBERT and a reference transcript".into(),
                ));
            }
            if options.sv_embedding.is_some() {
                return Err(Error::ConfigError(
                    "SV embeddings are only supported with v2Pro models".into(),
                ));
            }
        }
        let mut cached =
            self.compute_ref_features(ref_audio.as_ref(), ref_text, options, cancel)?;
        crate::check_cancelled(cancel)?;
        if let Some(sovits) = self.sovits_model.as_ref() {
            cached.sovits_conditioning = Some(sovits.compute_speaker_conditioning(
                cached.ref_mel.as_ref(),
                cached.sv_embedding.as_ref(),
            )?);
        }
        self.cache_speaker(key, cached.clone());
        Ok(cached)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_target_features(
        text_frontend: &mut TextFrontend,
        bert_model: &mut Option<BertModel>,
        device: &Device,
        gpt: &GPTModel,
        ref_feats: &CachedSpeaker,
        text: &str,
        language: Language,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<PreparedTarget> {
        crate::check_cancelled(cancel)?;
        let target_start = Instant::now();
        let target = text_frontend.prepare_sentence(text, language)?;
        let target_ms = target_start.elapsed().as_millis();

        crate::check_cancelled(cancel)?;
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
    fn compute_ref_features(
        &mut self,
        ref_audio: &Path,
        ref_text: &str,
        options: &InferenceOptions,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<CachedSpeaker> {
        let language = options.prompt_language;
        let device = &self.device;
        crate::check_cancelled(cancel)?;
        let (ref_phoneme_ids, ref_bert_aligned) = if !ref_text.is_empty() {
            let terminated = terminate_reference_text(ref_text, language);
            let reference = self.text_frontend.prepare_sentence(&terminated, language)?;
            crate::check_cancelled(cancel)?;
            let aligned = match self.gpt_model.as_ref() {
                Some(gpt) => aligned_bert(
                    self.bert_model.as_mut(),
                    gpt,
                    &reference,
                    device,
                    "Reference",
                )?,
                None => None,
            };
            (reference.phones, aligned)
        } else {
            (vec![], None)
        };

        crate::check_cancelled(cancel)?;
        let prompt_tokens = if let Some(hubert) = self.hubert_model.as_mut() {
            let features = hubert.extract(ref_audio).map_err(|e| {
                Error::InferenceError(format!("Reference HuBERT extraction failed: {e}"))
            })?;
            let features = features.to_device(device).map_err(|e| {
                Error::InferenceError(format!("Reference HuBERT device transfer failed: {e}"))
            })?;
            tracing::info!("Extracted Hubert features: {:?}", features.dims());
            let tokenizer = self.semantic_tokenizer.as_ref().ok_or_else(|| {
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

        crate::check_cancelled(cancel)?;
        let (ref_mel, flow_prompt) = if let Some(model) = self.flow_matching.as_ref() {
            let (stft, prompt) =
                model.prepare(ref_audio, &prompt_tokens, &ref_phoneme_ids, device)?;
            (Some(stft), Some(prompt))
        } else {
            let vits = self
                .sovits_model
                .as_ref()
                .ok_or_else(|| Error::ModelLoadError("SoVITS model not loaded".into()))?;
            (
                ref_audio::extract_ref_mel(ref_audio, device, vits.sampling_rate(), vits.n_mels())?,
                None,
            )
        };
        crate::check_cancelled(cancel)?;
        let sv_embedding = match options.sv_embedding.as_deref() {
            Some(path) => Some(load_sv_embedding(path, device)?),
            None if self.sovits_requires_sv() => match self.sv_model.as_ref() {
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
            sovits_conditioning: None,
            flow_prompt,
        })
    }
}

/// Match upstream `TTS.py` by closing unterminated reference transcripts before normalization and
/// BERT so the prompt does not fuse directly into the start of the target utterance.
fn terminate_reference_text(ref_text: &str, language: Language) -> Cow<'_, str> {
    let trimmed = ref_text.trim_end();
    if trimmed.is_empty() || !trimmed.chars().any(char::is_alphanumeric) {
        return Cow::Borrowed(ref_text);
    }
    let last_inner = trimmed.chars().rev().find(|ch| {
        !matches!(
            ch,
            '”' | '’' | '」' | '』' | '》' | '】' | '）' | ')' | ']' | '"'
        )
    });
    if last_inner.is_some_and(|ch| {
        matches!(
            ch,
            '，' | '。' | '？' | '！' | ',' | '.' | '?' | '!' | '~' | '～' | '：' | '—' | '…' | '-'
        )
    }) {
        return Cow::Borrowed(ref_text);
    }
    let terminator = if language == Language::English {
        '.'
    } else {
        '。'
    };
    let mut terminated = String::with_capacity(trimmed.len() + terminator.len_utf8());
    terminated.push_str(trimmed);
    terminated.push(terminator);
    Cow::Owned(terminated)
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
    let has_chinese = text.language != Language::English
        && text
            .segments
            .iter()
            .any(|seg| matches!(seg, ModelSegment::Chinese { .. }));
    if !has_chinese {
        return gpt.project_zero_bert(text.phones.len());
    }
    let Some(bert) = bert else { return Ok(None) };
    align_segments_bert(
        gpt,
        &text.segments,
        |segment_text| {
            let features = bert.extract(segment_text).map_err(|e| {
                Error::InferenceError(format!("{stage} BERT extraction failed: {e}"))
            })?;
            features.to_device(device).map_err(|e| {
                Error::InferenceError(format!("{stage} BERT device transfer failed: {e}"))
            })
        },
        stage,
    )
}

fn align_segments_bert(
    gpt: &GPTModel,
    segments: &[ModelSegment],
    mut extract_chinese: impl FnMut(&str) -> Result<Tensor>,
    stage: &str,
) -> Result<Option<Tensor>> {
    let mut parts = Vec::with_capacity(segments.len());
    for segment in segments {
        match segment {
            ModelSegment::Chinese {
                text,
                word2ph,
                phone_len,
            } => {
                let features = extract_chinese(text)?;
                let aligned = gpt
                    .project_and_align_bert(&features, word2ph, *phone_len)
                    .map_err(|e| {
                        Error::InferenceError(format!("{stage} BERT alignment failed: {e}"))
                    })?;
                parts.push(aligned);
            }
            ModelSegment::English { phone_len } => {
                let Some(zeros) = gpt.project_zero_bert(*phone_len)? else {
                    return Ok(None);
                };
                parts.push(zeros.contiguous()?);
            }
        }
    }
    match parts.len() {
        0 => Ok(None),
        1 => Ok(parts.pop()),
        _ => {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 1)
                .map(Some)
                .map_err(|e| Error::InferenceError(format!("{stage} BERT alignment failed: {e}")))
        }
    }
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
                sovits_conditioning: None,
                flow_prompt: None,
            };
            let prepared = Pipeline::prepare_target_features(
                &mut frontend,
                &mut None,
                &Device::Cpu,
                &gpt,
                &cached,
                target,
                Language::Auto,
                None,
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

    #[test]
    fn mixed_text_uses_exact_chinese_bert_and_zero_bert_bias_for_english() -> Result<()> {
        let gpt = crate::models::gpt::test_model();
        let frontend = TextFrontend::new()?;
        for (sample, expected_chinese) in [
            (
                "今天我们用Python和Rust写一个Hello World程序。",
                vec!["今天我们用", "和", "写一个", "程序."],
            ),
            (
                "HTTP API 已经就绪，请把音量调到50%。",
                vec!["已经就绪,请把音量调到百分之五十."],
            ),
            ("2026年你好", vec!["二零二六年你好"]),
        ] {
            let prepared = frontend.prepare_sentence(sample, Language::Auto)?;
            let mut seen_chinese = Vec::new();
            let mut next_tag = 1usize;
            let aligned = align_segments_bert(
                &gpt,
                &prepared.segments,
                |seg_text| {
                    seen_chinese.push(seg_text.to_string());
                    let n = seg_text.chars().count();
                    let mut data = vec![0.0f32; (n + 2) * 1024];
                    data[0] = 999.0; // [CLS]
                    for i in 0..n {
                        data[(i + 1) * 1024] = (next_tag + i) as f32;
                    }
                    data[(n + 1) * 1024] = -999.0; // [SEP]
                    next_tag += n;
                    Ok(Tensor::from_vec(data, (1, n + 2, 1024), &Device::Cpu)?)
                },
                "Target",
            )?
            .unwrap();

            assert_eq!(seen_chinese, expected_chinese, "{sample}");
            assert!(aligned.is_contiguous(), "{sample}");
            assert_eq!(aligned.dims(), &[1, prepared.phones.len(), 16], "{sample}");

            let mut expected_tags = Vec::new();
            let mut tag = 1usize;
            for seg in &prepared.segments {
                match seg {
                    ModelSegment::Chinese { word2ph, .. } => {
                        for &count in word2ph {
                            for _ in 0..count {
                                expected_tags.push(tag as f32);
                            }
                            tag += 1;
                        }
                    }
                    ModelSegment::English { phone_len } => {
                        expected_tags.extend(std::iter::repeat_n(0.0, *phone_len));
                    }
                }
            }

            let rows = aligned.squeeze(0)?.to_vec2::<f32>()?;
            for (i, (row, expected_tag)) in rows.iter().zip(expected_tags).enumerate() {
                assert_eq!(row[0], expected_tag, "{sample}: phone {i} dim 0");
                for (j, &value) in row.iter().enumerate().skip(1) {
                    assert_eq!(value, j as f32 / 16.0, "{sample}: phone {i} dim {j}");
                }
            }
        }

        // Pure English submitted under explicit Chinese language still uses projection bias only.
        let ascii_as_zh = frontend.prepare_sentence("Hello world.", Language::Chinese)?;
        let bias_only = aligned_bert(None, &gpt, &ascii_as_zh, &Device::Cpu, "Target")?.unwrap();
        assert_eq!(bias_only.dims(), &[1, ascii_as_zh.phones.len(), 16]);
        for row in bias_only.squeeze(0)?.to_vec2::<f32>()? {
            for (j, &value) in row.iter().enumerate() {
                assert_eq!(value, j as f32 / 16.0);
            }
        }
        Ok(())
    }

    #[test]
    fn unterminated_reference_text_gets_closing_punctuation_before_bert() -> Result<()> {
        let frontend = TextFrontend::new()?;
        assert_eq!(
            terminate_reference_text("会战兵力是八十万对六十万，优势在我", Language::Auto),
            "会战兵力是八十万对六十万，优势在我。"
        );
        assert_eq!(
            terminate_reference_text("优势在我[wo3]", Language::Chinese),
            "优势在我[wo3]。"
        );
        assert_eq!(
            terminate_reference_text("优势在我。  ", Language::Auto),
            "优势在我。  "
        );
        assert_eq!(
            terminate_reference_text("他说：“优势在我。”", Language::Auto),
            "他说：“优势在我。”"
        );
        assert_eq!(
            terminate_reference_text("Exhibition", Language::English),
            "Exhibition."
        );
        assert_eq!(terminate_reference_text("   ", Language::Auto), "   ");
        assert_eq!(terminate_reference_text("🙂", Language::Auto), "🙂");
        // Appending '。' preserves inline pinyin overrides and avoids triggering "等." -> "等等".
        let deng = frontend.prepare_sentence(
            &terminate_reference_text("等等", Language::Chinese),
            Language::Chinese,
        )?;
        assert_eq!(deng.normalized, "等等.");
        let deng_single = frontend.prepare_sentence(
            &terminate_reference_text("再等", Language::Chinese),
            Language::Chinese,
        )?;
        assert_eq!(deng_single.normalized, "再等.");
        // English under Auto still yields the exact same phones as an explicit trailing '.'.
        let auto_en = frontend.prepare_sentence(
            &terminate_reference_text("Wait", Language::Auto),
            Language::Auto,
        )?;
        let explicit_en = frontend.prepare_sentence("Wait.", Language::English)?;
        assert_eq!(auto_en.phones, explicit_en.phones);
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
                sovits_conditioning: None,
                flow_prompt: None,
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
                .get_ref_features_cancellable("missing.wav", "你好", &options, None)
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
                .get_ref_features_cancellable("missing.wav", "你好", &options, None)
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
                .get_ref_features_cancellable("missing.wav", "你好", &options, None)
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
    fn unbundled_cfm_reload_reports_conversion_and_preserves_speakers() -> Result<()> {
        let mut pipeline = cached_pipeline();
        let old = tempfile::NamedTempFile::new().unwrap();
        let weights = HashMap::from([(
            "cfm.estimator.proj_out.weight",
            Tensor::new(&[0f32], &Device::Cpu)?,
        )]);
        candle_core::safetensors::save(&weights, old.path())?;
        let err = pipeline.load_sovits(old.path()).unwrap_err();
        assert!(err.to_string().contains("--vocoder"), "{err}");
        assert_eq!(pipeline.ref_cache.len(), 1);
        assert_eq!(pipeline.ref_cache_order.len(), 1);
        Ok(())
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
