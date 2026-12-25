//! Inference Module
//!
//! Main pipeline for TTS inference

use crate::config::Config;
use crate::models::{
    BertModel, BigVGAN, GPTModel, HubertModel, SemanticTokenizer, SoVITSModel, SvModel,
};
use crate::text_frontend::TextFrontend;
use crate::utils::{AudioBuffer, StateDict, load_safetensors_with_device};
use crate::{Error, Result};
use candle_core::Device;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::time::Instant;

mod flow_matching;
use flow_matching::FlowMatching;
mod options;
mod ref_audio;
mod speaker;
mod split;

pub use options::{InferenceOptions, InferenceOptionsBuilder, validate_sentence_timing};
use speaker::{CachedSpeaker, PreparedTarget, SpeakerCacheKey};
use split::split_text;
pub use split::{
    SplitMethod, split_cut5_for_language, split_sentences, split_sentences_for_language,
};

/// Device and feature extractors that can be shared by multiple model pipelines.
/// Model clones are cheap because BERT, HuBERT, and SV keep their weights behind `Arc`.
#[derive(Clone)]
pub struct SharedPipelineResources {
    device: Device,
    bert_model: Option<BertModel>,
    hubert_model: Option<HubertModel>,
    sv_model: Option<SvModel>,
}

fn bert_f32_override_enabled() -> bool {
    std::env::var("GPT_SOVITS_BERT_F32").as_deref() == Ok("1")
}

fn select_bert_dtype(device: &Device, force_f32: bool) -> candle_core::DType {
    select_bert_dtype_for_backend(matches!(device, Device::Cuda(_)), force_f32)
}

fn select_bert_dtype_for_backend(is_cuda: bool, force_f32: bool) -> candle_core::DType {
    if is_cuda && !force_f32 {
        candle_core::DType::BF16
    } else {
        candle_core::DType::F32
    }
}

#[derive(Debug, Clone, Copy)]
enum DecodeBackend {
    Plain,
    KvCache,
    CudaGraph,
}

impl DecodeBackend {
    fn profile_mode(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::KvCache => "kv",
            Self::CudaGraph => "cuda-graph",
        }
    }

    fn generated_suffix(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::KvCache => " (kv_cache)",
            Self::CudaGraph => " (cuda-graph)",
        }
    }

    fn generate_semantic_tokens(
        self,
        gpt: &GPTModel,
        ref_feats: &CachedSpeaker,
        prepared: &PreparedTarget,
        options: &InferenceOptions,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<Vec<usize>> {
        crate::check_cancelled(cancel)?;
        if ref_feats.prompt_tokens.is_empty() {
            tracing::warn!(
                "Reference semantic tokens are missing; using legacy GPT compatibility decoding"
            );
            return gpt.generate_with_features_cancellable(
                &prepared.phoneme_ids,
                prepared.combined_bert.as_ref(),
                None,
                options.top_k,
                options.top_p,
                options.temperature,
                options.repetition_penalty,
                options.max_tokens,
                cancel,
            );
        }

        match self {
            Self::Plain => match cancel {
                Some(token) => gpt.generate_with_prompts_aligned_bert_cancellable(
                    &prepared.phoneme_ids,
                    &ref_feats.prompt_tokens,
                    prepared.combined_bert.as_ref(),
                    options.top_k,
                    options.top_p,
                    options.temperature,
                    options.repetition_penalty,
                    options.max_tokens,
                    token,
                ),
                None => gpt.generate_with_prompts_aligned_bert(
                    &prepared.phoneme_ids,
                    &ref_feats.prompt_tokens,
                    prepared.combined_bert.as_ref(),
                    options.top_k,
                    options.top_p,
                    options.temperature,
                    options.repetition_penalty,
                    options.max_tokens,
                ),
            },
            Self::KvCache => match cancel {
                Some(token) => gpt.generate_with_prompts_aligned_bert_kv_cache_cancellable(
                    &prepared.phoneme_ids,
                    &ref_feats.prompt_tokens,
                    prepared.combined_bert.as_ref(),
                    options.top_k,
                    options.top_p,
                    options.temperature,
                    options.repetition_penalty,
                    options.max_tokens,
                    token,
                ),
                None => gpt.generate_with_prompts_aligned_bert_kv_cache(
                    &prepared.phoneme_ids,
                    &ref_feats.prompt_tokens,
                    prepared.combined_bert.as_ref(),
                    options.top_k,
                    options.top_p,
                    options.temperature,
                    options.repetition_penalty,
                    options.max_tokens,
                ),
            },
            Self::CudaGraph => {
                let max_kv_len = prepared.phoneme_ids.len()
                    + ref_feats.prompt_tokens.len()
                    + options.max_tokens
                    + 32;
                gpt.generate_with_cuda_graph_inner(
                    &prepared.phoneme_ids,
                    &ref_feats.prompt_tokens,
                    prepared.combined_bert.as_ref(),
                    options.top_k,
                    options.top_p,
                    options.temperature,
                    options.repetition_penalty,
                    options.max_tokens,
                    max_kv_len,
                    cancel,
                )
            }
        }
    }

    fn log_generated(self, token_count: usize, max_tokens: usize) {
        tracing::info!(
            "Generated {} semantic tokens{}",
            token_count,
            self.generated_suffix()
        );
        if token_count >= max_tokens {
            tracing::warn!(
                "Generated token count reached max_tokens={} in {} mode; output may be truncated",
                max_tokens,
                self.profile_mode()
            );
        }
    }
}

/// Main TTS inference pipeline
pub struct Pipeline {
    config: Config,
    text_frontend: TextFrontend,
    device: Device,
    gpt_model: Option<GPTModel>,
    sovits_model: Option<SoVITSModel>,
    flow_matching: Option<Box<FlowMatching>>,
    bert_model: Option<BertModel>,
    hubert_model: Option<HubertModel>,
    sv_model: Option<SvModel>,
    bigvgan_model: Option<BigVGAN>,
    semantic_tokenizer: Option<SemanticTokenizer>,
    ref_cache: HashMap<SpeakerCacheKey, CachedSpeaker>,
    ref_cache_order: VecDeque<SpeakerCacheKey>,
    ref_cache_capacity: usize,
}

impl Pipeline {
    pub fn new(config: Config) -> Result<Self> {
        if config.half_precision {
            tracing::warn!(
                "FP16 SoVITS is disabled because it can produce silent audio; using F32"
            );
        }
        let device = config.candle_device();
        Self::new_with_parts(config, device, None, None, None)
    }

    pub fn new_with_shared_resources(
        config: Config,
        resources: &SharedPipelineResources,
    ) -> Result<Self> {
        Self::new_with_parts(
            config,
            resources.device.clone(),
            resources.bert_model.clone(),
            resources.hubert_model.clone(),
            resources.sv_model.clone(),
        )
    }

    fn new_with_parts(
        config: Config,
        device: Device,
        bert_model: Option<BertModel>,
        hubert_model: Option<HubertModel>,
        sv_model: Option<SvModel>,
    ) -> Result<Self> {
        Ok(Self {
            config,
            text_frontend: TextFrontend::new()?,
            device,
            gpt_model: None,
            sovits_model: None,
            flow_matching: None,
            bert_model,
            hubert_model,
            sv_model,
            bigvgan_model: None,
            semantic_tokenizer: None,
            ref_cache: HashMap::new(),
            ref_cache_order: VecDeque::new(),
            ref_cache_capacity: 16,
        })
    }

    pub fn shared_resources(&self) -> SharedPipelineResources {
        SharedPipelineResources {
            device: self.device.clone(),
            bert_model: self.bert_model.clone(),
            hubert_model: self.hubert_model.clone(),
            sv_model: self.sv_model.clone(),
        }
    }

    pub fn load_gpt<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let dtype = self.config.gpt_dtype();
        let model =
            GPTModel::load_with_device(path.as_ref().to_str().unwrap(), &self.device, dtype)?;
        self.gpt_model = Some(model);
        self.clear_speaker_cache();
        Ok(())
    }

    pub fn load_sovits<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let dtype = self.config.candle_dtype();
        let mut state_dict = StateDict::new(load_safetensors_with_device(path, &self.device)?);
        // Build the whole pair before replacing the current model or invalidating its speakers.
        let version = crate::config::FlowVariant::detect(state_dict.keys().map(String::as_str))?;
        let (vits, flow_matching) = match version {
            Some(version) => (
                None,
                Some(Box::new(FlowMatching::load(
                    &mut state_dict,
                    &self.device,
                    version,
                )?)),
            ),
            None => (
                Some(SoVITSModel::from_state_dict(
                    &state_dict,
                    &self.device,
                    dtype,
                )?),
                None,
            ),
        };
        let tokenizer = SemanticTokenizer::from_state_dict(&state_dict, &self.device)?;
        self.sovits_model = vits;
        self.flow_matching = flow_matching;
        self.semantic_tokenizer = Some(tokenizer);
        self.clear_speaker_cache();
        Ok(())
    }

    pub fn load_bert<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let path_str = path.as_ref().to_str().ok_or_else(|| {
            Error::ModelLoadError(format!("Non-UTF-8 BERT path: {}", path.as_ref().display()))
        })?;
        let bert_dtype = select_bert_dtype(&self.device, bert_f32_override_enabled());
        let model = match bert_dtype {
            candle_core::DType::BF16 => BertModel::load_bf16(path_str, &self.device)?,
            _ => BertModel::load_with_device(path_str, &self.device)?,
        };
        tracing::info!(
            "Loaded BERT model on {} ({:?})",
            model.device(),
            model.dtype()
        );
        self.bert_model = Some(model);
        self.clear_speaker_cache();
        Ok(())
    }

    pub fn load_hubert<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let path_str = path.as_ref().to_str().ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Non-UTF-8 HuBERT path: {}",
                path.as_ref().display()
            ))
        })?;
        // HuBERT only runs once per uncached reference clip; keeping it on CPU F32
        // frees ~360 MiB of VRAM with zero impact on warm latency or VQ parity.
        let model = HubertModel::load_with_device(path_str, &Device::Cpu)?;
        tracing::info!(
            "Loaded HuBERT model on {} (F32, reference cache path)",
            model.device()
        );
        self.hubert_model = Some(model);
        self.clear_speaker_cache();
        Ok(())
    }

    /// Load the ERes2NetV2 speaker-verification extractor used to compute v2Pro SV embeddings
    /// on the fly whenever no precomputed `sv_embedding` file is provided.
    pub fn load_sv<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let path_str = path.as_ref().to_str().ok_or_else(|| {
            Error::ModelLoadError(format!("Non-UTF-8 SV path: {}", path.as_ref().display()))
        })?;
        // ERes2NetV2 only runs once per uncached v2Pro reference clip without a precomputed
        // embedding; keeping it on CPU F32 frees ~175 MiB of VRAM and matches offline extraction.
        let model = SvModel::load_with_device(path_str, &Device::Cpu)?;
        tracing::info!(
            "Loaded SV model on {} (F32, reference cache path)",
            model.device()
        );
        self.sv_model = Some(model);
        self.clear_speaker_cache();
        Ok(())
    }

    /// Reduce sampling steps for v3, v4 and v5 Dev or reuse approximate reference
    /// attention keys and values for v5 Turbo. This may change timbre. Loading
    /// a new model resets the setting. The v2 family ignores it.
    pub fn set_fast_sampling(&mut self, enabled: bool) {
        if let Some(model) = &mut self.flow_matching {
            model.fast_sampling = enabled;
        }
    }

    /// Returns `true` when the loaded SoVITS model is a v2Pro/v2ProPlus checkpoint that uses
    /// a speaker-verification embedding.
    pub fn sovits_requires_sv(&self) -> bool {
        self.sovits_model
            .as_ref()
            .is_some_and(SoVITSModel::requires_sv_embedding)
    }

    /// Returns `true` when an ERes2NetV2 SV extractor model is loaded on this pipeline.
    pub fn has_sv_model(&self) -> bool {
        self.sv_model.is_some()
    }

    pub fn load_semantic_tokenizer<P: AsRef<Path>>(&mut self, sovits_path: P) -> Result<()> {
        let tokenizer = SemanticTokenizer::load_with_device(
            sovits_path.as_ref().to_str().unwrap(),
            &self.device,
        )?;
        self.semantic_tokenizer = Some(tokenizer);
        self.clear_speaker_cache();
        Ok(())
    }

    pub fn load_bigvgan<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let model = BigVGAN::load_with_device(path.as_ref().to_str().unwrap(), &self.device)?;
        self.bigvgan_model = Some(model);
        Ok(())
    }

    /// Mutable frontend access invalidates reference features.
    pub fn text_frontend_mut(&mut self) -> &mut TextFrontend {
        self.clear_speaker_cache();
        &mut self.text_frontend
    }
    /// Mutable model access invalidates reference features.
    pub fn hubert_model(&mut self) -> &mut Option<HubertModel> {
        self.clear_speaker_cache();
        &mut self.hubert_model
    }
    /// Mutable model access invalidates reference features.
    pub fn bert_model(&mut self) -> &mut Option<BertModel> {
        self.clear_speaker_cache();
        &mut self.bert_model
    }
    pub fn gpt_model(&self) -> &Option<GPTModel> {
        &self.gpt_model
    }
    /// Direct access to the VITS model (v2 family). Use [Self::sampling_rate]
    /// or [Self::is_ready] to check for either acoustic backend.
    pub fn sovits_model(&self) -> &Option<SoVITSModel> {
        &self.sovits_model
    }
    pub fn bigvgan_model(&self) -> &Option<BigVGAN> {
        &self.bigvgan_model
    }
    /// Native waveform rate of the loaded acoustic model, in Hz.
    pub fn sampling_rate(&self) -> Option<u32> {
        self.sovits_model
            .as_ref()
            .map(SoVITSModel::sampling_rate)
            .or_else(|| {
                self.flow_matching
                    .as_ref()
                    .map(|model| model.version.sample_rate())
            })
    }
    pub fn is_ready(&self) -> bool {
        self.gpt_model.is_some() && self.sampling_rate().is_some()
    }

    /// Stream inference sentence-by-sentence.
    /// Splits `text` into sentences, yields one `AudioBuffer` per sentence as it's ready.
    /// Caller should preload speaker features first for best performance.
    pub fn inference_sentences<'a, P: AsRef<Path> + 'a>(
        &'a mut self,
        text: &'a str,
        reference_audio: P,
        reference_text: &'a str,
        options: &'a InferenceOptions,
        mode: &str,
        min_sentence_chars: usize,
    ) -> impl Iterator<Item = Result<AudioBuffer>> + 'a + use<'a, P> {
        self.inference_sentences_with_method(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_sentence_chars,
            SplitMethod::Sentence,
        )
    }

    /// Cancellable variant of [`Pipeline::inference_sentences`].
    #[allow(clippy::too_many_arguments)]
    pub fn inference_sentences_cancellable<'a, P: AsRef<Path> + 'a>(
        &'a mut self,
        text: &'a str,
        reference_audio: P,
        reference_text: &'a str,
        options: &'a InferenceOptions,
        mode: &str,
        min_sentence_chars: usize,
        cancel: &crate::CancelToken,
    ) -> impl Iterator<Item = Result<AudioBuffer>> + 'a + use<'a, P> {
        self.inference_sentences_with_method_cancellable(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_sentence_chars,
            SplitMethod::Sentence,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inference_sentences_with_method<'a, P: AsRef<Path> + 'a>(
        &'a mut self,
        text: &'a str,
        reference_audio: P,
        reference_text: &'a str,
        options: &'a InferenceOptions,
        mode: &str,
        min_sentence_chars: usize,
        split_method: SplitMethod,
    ) -> impl Iterator<Item = Result<AudioBuffer>> + 'a + use<'a, P> {
        self.inference_sentences_with_method_inner(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_sentence_chars,
            split_method,
            None,
        )
    }

    /// Cancellable variant of [`Pipeline::inference_sentences_with_method`].
    #[allow(clippy::too_many_arguments)]
    pub fn inference_sentences_with_method_cancellable<'a, P: AsRef<Path> + 'a>(
        &'a mut self,
        text: &'a str,
        reference_audio: P,
        reference_text: &'a str,
        options: &'a InferenceOptions,
        mode: &str,
        min_sentence_chars: usize,
        split_method: SplitMethod,
        cancel: &crate::CancelToken,
    ) -> impl Iterator<Item = Result<AudioBuffer>> + 'a + use<'a, P> {
        self.inference_sentences_with_method_inner(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_sentence_chars,
            split_method,
            Some(cancel.clone()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inference_sentences_with_method_inner<'a, P: AsRef<Path> + 'a>(
        &'a mut self,
        text: &'a str,
        reference_audio: P,
        reference_text: &'a str,
        options: &'a InferenceOptions,
        mode: &str,
        min_sentence_chars: usize,
        split_method: SplitMethod,
        cancel: Option<crate::CancelToken>,
    ) -> impl Iterator<Item = Result<AudioBuffer>> + 'a + use<'a, P> {
        let sentences = split_text(text, min_sentence_chars, options.language, split_method);
        log_split_plan(
            "stream",
            text,
            &sentences,
            split_method,
            min_sentence_chars,
            options.max_tokens,
        );
        SentenceIterator {
            pipeline: self,
            sentences,
            index: 0,
            reference_audio: reference_audio.as_ref().to_path_buf(),
            reference_text,
            options,
            mode: mode.to_string(),
            cancel,
        }
    }

    /// Run synthesis through the selected GPT decoding implementation.
    pub fn inference_with_mode<P: AsRef<Path>>(
        &mut self,
        mode: &str,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
    ) -> Result<AudioBuffer> {
        self.inference_with_mode_inner(mode, text, reference_audio, reference_text, options, None)
    }

    /// Cancellable variant of [`Pipeline::inference_with_mode`].
    pub fn inference_with_mode_cancellable<P: AsRef<Path>>(
        &mut self,
        mode: &str,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        cancel: &crate::CancelToken,
    ) -> Result<AudioBuffer> {
        self.inference_with_mode_inner(
            mode,
            text,
            reference_audio,
            reference_text,
            options,
            Some(cancel),
        )
    }

    fn inference_with_mode_inner<P: AsRef<Path>>(
        &mut self,
        mode: &str,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<AudioBuffer> {
        let backend = match mode {
            "auto" if self.automatic_inference_mode() == "cuda-graph" => DecodeBackend::CudaGraph,
            "auto" => DecodeBackend::KvCache,
            "plain" => DecodeBackend::Plain,
            "kv" => DecodeBackend::KvCache,
            "cuda-graph" => DecodeBackend::CudaGraph,
            _ => {
                return Err(Error::ConfigError(format!(
                    "Unsupported inference mode: {mode}"
                )));
            }
        };
        self.inference_with_backend(
            backend,
            text,
            reference_audio,
            reference_text,
            options,
            cancel,
        )
    }

    /// Split text with the Python-compatible policy and concatenate synthesized chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn inference_split<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        mode: &str,
        min_chars: usize,
        gap_ms: u32,
        fade_ms: u32,
    ) -> Result<AudioBuffer> {
        self.inference_split_with_method(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_chars,
            gap_ms,
            fade_ms,
            SplitMethod::Sentence,
        )
    }

    /// Cancellable variant of [`Pipeline::inference_split`].
    #[allow(clippy::too_many_arguments)]
    pub fn inference_split_cancellable<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        mode: &str,
        min_chars: usize,
        gap_ms: u32,
        fade_ms: u32,
        cancel: &crate::CancelToken,
    ) -> Result<AudioBuffer> {
        self.inference_split_with_method_cancellable(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_chars,
            gap_ms,
            fade_ms,
            SplitMethod::Sentence,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inference_split_with_method<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        mode: &str,
        min_chars: usize,
        gap_ms: u32,
        fade_ms: u32,
        split_method: SplitMethod,
    ) -> Result<AudioBuffer> {
        self.inference_split_with_method_inner(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_chars,
            gap_ms,
            fade_ms,
            split_method,
            None,
        )
    }

    /// Cancellable variant of [`Pipeline::inference_split_with_method`].
    #[allow(clippy::too_many_arguments)]
    pub fn inference_split_with_method_cancellable<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        mode: &str,
        min_chars: usize,
        gap_ms: u32,
        fade_ms: u32,
        split_method: SplitMethod,
        cancel: &crate::CancelToken,
    ) -> Result<AudioBuffer> {
        self.inference_split_with_method_inner(
            text,
            reference_audio,
            reference_text,
            options,
            mode,
            min_chars,
            gap_ms,
            fade_ms,
            split_method,
            Some(cancel),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inference_split_with_method_inner<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        mode: &str,
        min_chars: usize,
        gap_ms: u32,
        fade_ms: u32,
        split_method: SplitMethod,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<AudioBuffer> {
        options.validate()?;
        validate_sentence_timing(gap_ms, fade_ms)?;
        crate::check_cancelled(cancel)?;
        let chunks = split_text(text, min_chars, options.language, split_method);
        log_split_plan(
            "buffered",
            text,
            &chunks,
            split_method,
            min_chars,
            options.max_tokens,
        );
        let reference_audio = reference_audio.as_ref().to_path_buf();
        self.get_ref_features_cancellable(&reference_audio, reference_text, options, cancel)?;

        let mut output: Option<AudioBuffer> = None;
        let chunk_total = chunks.len();
        for (index, chunk) in chunks.into_iter().enumerate() {
            crate::check_cancelled(cancel)?;
            let mut audio = self.inference_logged_chunk(
                mode,
                &chunk,
                &reference_audio,
                reference_text,
                options,
                (index, chunk_total),
                cancel,
            )?;
            if fade_ms > 0 {
                audio.fade_in(fade_ms);
                audio.fade_out(fade_ms);
            }
            if let Some(current) = output.as_mut() {
                if gap_ms > 0 {
                    let gap_samples = (gap_ms as f32 * current.sample_rate as f32 / 1000.0)
                        as usize
                        * current.channels as usize;
                    current.concat(&AudioBuffer::new(
                        vec![0.0; gap_samples],
                        current.sample_rate,
                        current.channels,
                    ))?;
                }
                current.concat(&audio)?;
            } else {
                output = Some(audio);
            }
        }
        output.ok_or_else(|| Error::InferenceError("No sentence chunks generated".to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    fn inference_logged_chunk<P: AsRef<Path>>(
        &mut self,
        mode: &str,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        chunk_progress: (usize, usize),
        cancel: Option<&crate::CancelToken>,
    ) -> Result<AudioBuffer> {
        let (index, total) = chunk_progress;
        let spoken_chars = spoken_char_count(text);
        let preview = text_preview_for_logs(text, 48);
        let span = tracing::info_span!(
            "tts_chunk",
            chunk_index = index + 1,
            chunk_total = total,
            chars = spoken_chars,
            preview = %preview
        );
        let _guard = span.enter();

        tracing::info!(
            mode = mode,
            max_tokens = options.max_tokens,
            seed = ?options.seed.map(|seed| seed.wrapping_add(index as u64)),
            "synthesizing chunk"
        );
        let start = Instant::now();
        let mut options = options.clone();
        options.seed = options.seed.map(|seed| seed.wrapping_add(index as u64));
        let audio = self.inference_with_mode_inner(
            mode,
            text,
            reference_audio,
            reference_text,
            &options,
            cancel,
        )?;
        log_chunk_result(text, &audio, start.elapsed().as_millis());
        Ok(audio)
    }

    /// Select the production decode path for the active device and model dtype.
    pub fn automatic_inference_mode(&self) -> &'static str {
        let graph_disabled = std::env::var("GPT_SOVITS_DISABLE_CUDA_GRAPH").as_deref() == Ok("1");
        let graph_supported = matches!(self.device, Device::Cuda(_))
            && self
                .gpt_model
                .as_ref()
                .is_none_or(|model| model.dtype() == candle_core::DType::F32);
        if graph_supported && !graph_disabled {
            "cuda-graph"
        } else {
            "kv"
        }
    }

    /// Reset only the backend RNG. Use `InferenceOptions::seed` for complete,
    /// request-local GPT sampling and SoVITS noise control.
    #[deprecated(note = "use InferenceOptions::seed for request-local synthesis")]
    pub fn set_seed(&self, seed: u64) -> Result<()> {
        self.device.set_seed(seed)?;
        Ok(())
    }

    fn configure_sampling(&self, seed: Option<u64>) -> Result<()> {
        if let Some(gpt) = &self.gpt_model {
            gpt.set_sampling_seed(seed)?;
        }
        // Keep acoustic noise independent of the semantic sampling stream.
        let seed = seed.map(|seed| seed ^ 0x9e37_79b9_7f4a_7c15);
        if let Some(sovits) = &self.sovits_model {
            sovits.set_sampling_seed(seed)?;
        }
        if let Some(model) = &self.flow_matching {
            model.rng.set_seed(seed)?;
        }
        Ok(())
    }

    pub fn inference<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
    ) -> Result<AudioBuffer> {
        self.inference_with_backend(
            DecodeBackend::Plain,
            text,
            reference_audio,
            reference_text,
            options,
            None,
        )
    }

    pub fn inference_kv_cache<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
    ) -> Result<AudioBuffer> {
        self.inference_with_backend(
            DecodeBackend::KvCache,
            text,
            reference_audio,
            reference_text,
            options,
            None,
        )
    }

    /// Like `inference_kv_cache` but accelerated with a CUDA graph for the decode loop.
    ///
    /// The CUDA path validates its first graph result before sampling and continues from
    /// a guarded KV state if capture is not numerically correct. Non-CUDA devices use
    /// static KV without graph capture when this method is called explicitly.
    pub fn inference_cuda_graph<P: AsRef<Path>>(
        &mut self,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
    ) -> Result<AudioBuffer> {
        self.inference_with_backend(
            DecodeBackend::CudaGraph,
            text,
            reference_audio,
            reference_text,
            options,
            None,
        )
    }

    fn inference_with_backend<P: AsRef<Path>>(
        &mut self,
        backend: DecodeBackend,
        text: &str,
        reference_audio: P,
        reference_text: &str,
        options: &InferenceOptions,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<AudioBuffer> {
        options.validate()?;
        crate::check_cancelled(cancel)?;
        self.configure_sampling(options.seed)?;
        // Plain mode historically validates models before accessing reference features.
        if matches!(backend, DecodeBackend::Plain) {
            if self.gpt_model.is_none() {
                return Err(Error::ModelLoadError("GPT model not loaded".to_string()));
            }
            if self.sampling_rate().is_none() {
                return Err(Error::ModelLoadError("SoVITS model not loaded".to_string()));
            }
        }
        let total_start = Instant::now();

        let ref_start = Instant::now();
        let ref_feats =
            self.get_ref_features_cancellable(&reference_audio, reference_text, options, cancel)?;
        let ref_ms = ref_start.elapsed().as_millis();

        let sample_rate = self
            .sampling_rate()
            .ok_or_else(|| Error::ModelLoadError("SoVITS model not loaded".into()))?;
        let gpt = self
            .gpt_model
            .as_ref()
            .ok_or_else(|| Error::ModelLoadError("GPT model not loaded".to_string()))?;
        let prepared = Self::prepare_target_features(
            &mut self.text_frontend,
            &mut self.bert_model,
            &self.device,
            gpt,
            &ref_feats,
            text,
            options.language,
            cancel,
        )?;

        let gpt_start = Instant::now();
        let semantic_tokens =
            backend.generate_semantic_tokens(gpt, &ref_feats, &prepared, options, cancel)?;
        let gpt_ms = gpt_start.elapsed().as_millis();
        backend.log_generated(semantic_tokens.len(), options.max_tokens);

        crate::check_cancelled(cancel)?;
        let sovits_start = Instant::now();
        let trace_dir = (matches!(backend, DecodeBackend::CudaGraph)
            && std::env::var("SOVITS_DEBUG").is_ok())
        .then_some(Path::new("."));
        let audio_samples = if let Some(model) = &mut self.flow_matching {
            let prompt = ref_feats
                .flow_prompt
                .as_ref()
                .ok_or_else(|| Error::InferenceError("missing CFM prompt".into()))?;
            model.synthesize(
                prompt,
                &semantic_tokens,
                &prepared.target_phoneme_ids,
                options.speed,
                trace_dir,
                cancel,
            )?
        } else {
            let sovits = self
                .sovits_model
                .as_ref()
                .ok_or_else(|| Error::ModelLoadError("SoVITS model not loaded".into()))?;
            let precomputed_conditioning = ref_feats
                .sovits_conditioning
                .as_ref()
                .map(|(ge, ge_enc)| (ge, ge_enc));
            sovits
                .synthesize_internal_with_conditioning(
                    &semantic_tokens,
                    &prepared.target_phoneme_ids,
                    ref_feats.ref_mel.as_ref(),
                    ref_feats.sv_embedding.as_ref(),
                    precomputed_conditioning,
                    0.5,
                    options.speed,
                    trace_dir,
                    cancel,
                )?
                .1
        };
        let sovits_ms = sovits_start.elapsed().as_millis();
        tracing::info!(
            "profile mode={} target={}ms ref={}ms target_bert={}ms gpt={}ms sovits={}ms total={}ms tokens={} audio_samples={}",
            backend.profile_mode(),
            prepared.target_ms,
            ref_ms,
            prepared.bert_ms,
            gpt_ms,
            sovits_ms,
            total_start.elapsed().as_millis(),
            semantic_tokens.len(),
            audio_samples.len()
        );

        Ok(AudioBuffer::new(audio_samples, sample_rate, 1))
    }
}

/// Iterator that yields one `AudioBuffer` per sentence, advancing as each sentence is synthesized.
struct SentenceIterator<'a> {
    pipeline: &'a mut Pipeline,
    sentences: Vec<String>,
    index: usize,
    reference_audio: std::path::PathBuf,
    reference_text: &'a str,
    options: &'a InferenceOptions,
    mode: String,
    cancel: Option<crate::CancelToken>,
}

impl<'a> Iterator for SentenceIterator<'a> {
    type Item = Result<AudioBuffer>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.sentences.len() {
            return None;
        }
        if let Some(cancel) = &self.cancel
            && cancel.is_cancelled()
        {
            self.index = self.sentences.len();
            return Some(Err(Error::Cancelled));
        }
        let text = self.sentences[self.index].clone();
        self.index += 1;
        tracing::info!(
            "Streaming sentence {}/{}: {:?}",
            self.index,
            self.sentences.len(),
            text_preview_for_logs(&text, 72)
        );
        let result = self.pipeline.inference_logged_chunk(
            &self.mode,
            &text,
            &self.reference_audio,
            self.reference_text,
            self.options,
            (self.index - 1, self.sentences.len()),
            self.cancel.as_ref(),
        );
        if matches!(result, Err(Error::Cancelled)) {
            self.index = self.sentences.len();
        }
        Some(result)
    }
}

fn log_split_plan(
    context: &str,
    text: &str,
    chunks: &[String],
    split_method: SplitMethod,
    min_chars: usize,
    max_tokens: usize,
) {
    tracing::info!(
        context = context,
        split_method = ?split_method,
        text_chars = spoken_char_count(text),
        chunks = chunks.len(),
        min_chars = min_chars,
        max_tokens = max_tokens,
        "split text for inference"
    );
    if !chunk_text_logging_enabled() {
        return;
    }
    for (index, chunk) in chunks.iter().enumerate() {
        tracing::info!(
            context = context,
            chunk_index = index + 1,
            chunk_total = chunks.len(),
            chars = spoken_char_count(chunk),
            preview = %text_preview(chunk, 72),
            "planned chunk"
        );
    }
}

fn log_chunk_result(text: &str, audio: &AudioBuffer, elapsed_ms: u128) {
    let spoken_chars = spoken_char_count(text);
    let duration_s = audio.duration();
    let min_duration_s = suspicious_min_duration_s(spoken_chars);
    let chars_per_second = if duration_s > 0.0 {
        spoken_chars as f32 / duration_s
    } else {
        f32::INFINITY
    };

    if spoken_chars >= 8 && duration_s < min_duration_s {
        tracing::warn!(
            chars = spoken_chars,
            duration_s = format!("{duration_s:.3}"),
            min_expected_duration_s = format!("{min_duration_s:.3}"),
            chars_per_second = format!("{chars_per_second:.2}"),
            samples = audio.samples.len(),
            elapsed_ms = elapsed_ms,
            "chunk audio is unusually short for its text; possible early EOS or skipped words"
        );
    } else {
        tracing::info!(
            chars = spoken_chars,
            duration_s = format!("{duration_s:.3}"),
            chars_per_second = format!("{chars_per_second:.2}"),
            samples = audio.samples.len(),
            elapsed_ms = elapsed_ms,
            "chunk synthesized"
        );
    }
}

fn spoken_char_count(text: &str) -> usize {
    let mut in_annotation = false;
    text.chars()
        .filter(|c| {
            if in_annotation {
                if *c == ']' {
                    in_annotation = false;
                }
                return false;
            }
            if *c == '[' {
                in_annotation = true;
                return false;
            }
            !c.is_whitespace() && !is_punctuation_like(*c)
        })
        .count()
}

fn is_punctuation_like(c: char) -> bool {
    matches!(
        c,
        '\u{3000}'
            | '，'
            | '。'
            | '、'
            | '；'
            | '：'
            | '？'
            | '！'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '《'
            | '》'
            | '（'
            | '）'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | ','
            | '.'
            | ';'
            | ':'
            | '?'
            | '!'
            | '"'
            | '\''
            | '-'
            | '_'
            | '/'
            | '\\'
    )
}

fn suspicious_min_duration_s(spoken_chars: usize) -> f32 {
    (spoken_chars as f32 * 0.04).clamp(0.24, 2.4)
}

fn text_preview(text: &str, limit: usize) -> String {
    let mut preview: String = text.chars().take(limit).collect();
    if text.chars().count() > limit {
        preview.push_str("...");
    }
    preview
}

fn text_preview_for_logs(text: &str, limit: usize) -> String {
    if chunk_text_logging_enabled() {
        text_preview(text, limit)
    } else {
        "<redacted; set GPT_SOVITS_LOG_CHUNK_TEXT=1>".to_string()
    }
}

fn chunk_text_logging_enabled() -> bool {
    std::env::var("GPT_SOVITS_LOG_CHUNK_TEXT").as_deref() == Ok("1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_options_and_timing_fail_before_models_or_reference_access() {
        let mut pipeline = Pipeline::new(Config::builder().with_device("cpu").build()).unwrap();
        let invalid = InferenceOptions {
            max_tokens: 0,
            ..Default::default()
        };
        for mode in ["plain", "kv", "cuda-graph"] {
            let error = pipeline
                .inference_with_mode(mode, "hello", "missing.wav", "hello", &invalid)
                .unwrap_err();
            assert!(matches!(error, Error::ConfigError(_)), "{mode}: {error}");
        }
        let error = pipeline
            .inference_split_with_method(
                "hello",
                "missing.wav",
                "hello",
                &InferenceOptions::default(),
                "kv",
                12,
                u32::MAX,
                8,
                SplitMethod::Sentence,
            )
            .unwrap_err();
        assert!(matches!(error, Error::ConfigError(_)));
        assert!(error.to_string().contains("sentence_gap_ms"));
    }

    #[test]
    fn automatic_mode_uses_kv_on_cpu_without_loaded_models() {
        let pipeline = Pipeline::new(Config::builder().with_device("cpu").build()).unwrap();

        assert_eq!(pipeline.automatic_inference_mode(), "kv");
    }

    #[test]
    fn inference_mode_rejects_unknown_mode_before_model_access() {
        let mut pipeline = Pipeline::new(Config::builder().with_device("cpu").build()).unwrap();
        let options = InferenceOptions::default();
        let error = pipeline
            .inference_with_mode("bogus", "hello", "missing.wav", "prompt", &options)
            .expect_err("unknown mode should fail");

        assert!(matches!(error, Error::ConfigError(_)));
        assert!(error.to_string().contains("Unsupported inference mode"));
    }

    #[test]
    fn inference_entries_preserve_missing_model_error_precedence() {
        let mut pipeline = Pipeline::new(Config::builder().with_device("cpu").build()).unwrap();
        let options = InferenceOptions::default();
        for (mode, expected) in [
            ("plain", "GPT model not loaded"),
            ("kv", "SoVITS model not loaded"),
            ("cuda-graph", "SoVITS model not loaded"),
        ] {
            let direct = match mode {
                "plain" => pipeline.inference("hello", "missing.wav", "prompt", &options),
                "kv" => pipeline.inference_kv_cache("hello", "missing.wav", "prompt", &options),
                _ => pipeline.inference_cuda_graph("hello", "missing.wav", "prompt", &options),
            }
            .unwrap_err();
            let selected = pipeline
                .inference_with_mode(mode, "hello", "missing.wav", "prompt", &options)
                .unwrap_err();
            assert!(
                matches!(direct, Error::ModelLoadError(_)),
                "{mode}: {direct}"
            );
            assert!(direct.to_string().contains(expected), "{mode}: {direct}");
            assert_eq!(direct.to_string(), selected.to_string(), "{mode}");
        }
    }

    #[test]
    fn backend_profiling_labels_remain_stable() {
        for (backend, mode, suffix) in [
            (DecodeBackend::Plain, "plain", ""),
            (DecodeBackend::KvCache, "kv", " (kv_cache)"),
            (DecodeBackend::CudaGraph, "cuda-graph", " (cuda-graph)"),
        ] {
            assert_eq!(backend.profile_mode(), mode);
            assert_eq!(backend.generated_suffix(), suffix);
        }
    }

    #[test]
    fn spoken_char_count_ignores_punctuation_and_pronunciation_annotations() {
        assert_eq!(spoken_char_count("盖[gai4]追先帝之殊遇。"), 7);
        assert_eq!(spoken_char_count("！？。，"), 0);
    }

    #[test]
    fn text_preview_truncates_by_characters() {
        assert_eq!(text_preview("先帝创业未半", 20), "先帝创业未半");
        assert_eq!(text_preview("先帝创业未半而中道崩殂", 4), "先帝创业...");
    }

    #[test]
    fn bert_dtype_uses_bf16_on_cuda_unless_overridden() {
        assert_eq!(
            select_bert_dtype_for_backend(true, false),
            candle_core::DType::BF16
        );
        assert_eq!(
            select_bert_dtype_for_backend(true, true),
            candle_core::DType::F32
        );
        assert_eq!(
            select_bert_dtype_for_backend(false, false),
            candle_core::DType::F32
        );
        assert_eq!(
            select_bert_dtype_for_backend(false, true),
            candle_core::DType::F32
        );
    }

    #[test]
    fn cancelled_token_aborts_pipeline_entries_before_model_or_audio_access() {
        let mut pipeline = Pipeline::new(Config::builder().with_device("cpu").build()).unwrap();
        let options = InferenceOptions::default();
        let cancel = crate::CancelToken::new();
        cancel.cancel();

        let err = pipeline
            .preload_speaker_with_options_cancellable("missing.wav", "prompt", &options, &cancel)
            .unwrap_err();
        assert!(err.is_cancelled(), "{err}");

        for mode in ["auto", "plain", "kv", "cuda-graph"] {
            let err = pipeline
                .inference_with_mode_cancellable(
                    mode,
                    "hello",
                    "missing.wav",
                    "prompt",
                    &options,
                    &cancel,
                )
                .unwrap_err();
            assert!(err.is_cancelled(), "{mode}: {err}");
        }

        let err = pipeline
            .inference_split_with_method_cancellable(
                "第一句。第二句。",
                "missing.wav",
                "prompt",
                &options,
                "kv",
                4,
                0,
                0,
                SplitMethod::Sentence,
                &cancel,
            )
            .unwrap_err();
        assert!(err.is_cancelled(), "{err}");

        let mut iter = {
            let scoped_ref = cancel.clone();
            pipeline.inference_sentences_with_method_cancellable(
                "第一句。第二句。",
                "missing.wav",
                "prompt",
                &options,
                "kv",
                4,
                SplitMethod::Sentence,
                &scoped_ref,
            )
        };
        let first = iter.next().expect("iterator should yield Cancelled once");
        assert!(first.unwrap_err().is_cancelled());
        assert!(
            iter.next().is_none(),
            "cancelled sentence iterator must terminate after Err(Cancelled)"
        );
        drop(iter);

        let mid_cancel = crate::CancelToken::new();
        let mut iter = pipeline.inference_sentences_cancellable(
            "第一句。第二句。第三句。",
            "missing.wav",
            "prompt",
            &options,
            "kv",
            2,
            &mid_cancel,
        );
        let first_err = iter.next().unwrap().unwrap_err();
        assert!(!first_err.is_cancelled(), "{first_err}");
        mid_cancel.cancel();
        let second_err = iter.next().unwrap().unwrap_err();
        assert!(second_err.is_cancelled(), "{second_err}");
        assert!(iter.next().is_none());
    }
}
