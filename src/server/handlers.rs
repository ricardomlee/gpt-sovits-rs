use super::audio::{samples_to_pcm, streaming_wav_header};
use super::pipeline_registry::PipelineLease;
use super::request::{
    BatchItemResult, OpenAiSpeechRequest, ResolvedSynthesis, SynthesisOverrides, TtsBatchRequest,
    TtsRequest, resolve_synthesis, validate_text,
};
use super::response::{SpeechOutputFormat, add_synthesis_headers, json_error};
use super::state::AppState;
use axum::{
    Json,
    body::Body,
    extract::State,
    http::{StatusCode, header},
    response::Response,
};
use base64::Engine as _;
use gpt_sovits_rs::{AudioBuffer, CancelToken, Pipeline};
use tracing::{error, info, warn};

pub(super) fn validate_request_text(
    text: &str,
    field: &str,
    max_chars: usize,
) -> Result<(), String> {
    validate_text(text, field)?;
    let chars = text.chars().count();
    if chars > max_chars {
        Err(format!(
            "{field} exceeds the {max_chars} character limit ({chars} received)"
        ))
    } else {
        Ok(())
    }
}

fn synthesize(
    pipeline: &mut Pipeline,
    text: &str,
    settings: &ResolvedSynthesis,
    cancel: &CancelToken,
) -> gpt_sovits_rs::Result<AudioBuffer> {
    pipeline.set_fast_sampling(settings.fast);
    if settings.split_sentences {
        pipeline.inference_split_with_method_cancellable(
            text,
            &settings.refer_path,
            &settings.prompt_text,
            &settings.options,
            &settings.mode,
            settings.min_sentence_chars,
            settings.sentence_gap_ms,
            settings.sentence_fade_ms,
            settings.split_method,
            cancel,
        )
    } else {
        pipeline.inference_with_mode_cancellable(
            &settings.mode,
            text,
            &settings.refer_path,
            &settings.prompt_text,
            &settings.options,
            cancel,
        )
    }
}

pub(super) async fn run_buffered_inference(
    lease: PipelineLease,
    text: String,
    settings: ResolvedSynthesis,
) -> Result<gpt_sovits_rs::Result<AudioBuffer>, StatusCode> {
    lease
        .run_cancellable(move |pipeline, cancel| {
            let result = synthesize(pipeline, &text, &settings, cancel);
            if matches!(result, Err(gpt_sovits_rs::Error::Cancelled)) {
                info!("Buffered TTS inference cancelled by client");
            }
            result
        })
        .await
        .map_err(|e| {
            error!("spawn_blocking join error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR
        })
}

pub(super) async fn openai_speech_handler(
    State(state): State<AppState>,
    Json(req): Json<OpenAiSpeechRequest>,
) -> Result<Response<Body>, StatusCode> {
    if let Err(e) = validate_request_text(&req.input, "input", state.max_text_chars) {
        return Ok(json_error(StatusCode::BAD_REQUEST, e));
    }
    if req.voice.trim().is_empty() {
        return Ok(json_error(
            StatusCode::BAD_REQUEST,
            "voice must not be empty",
        ));
    }

    let response_format = match SpeechOutputFormat::parse(req.response_format.as_deref()) {
        Ok(format) => format,
        Err(e) => return Ok(json_error(StatusCode::BAD_REQUEST, e)),
    };
    let resolved = match resolve_synthesis(
        Some(&req.voice),
        req.text_language.as_deref(),
        None,
        None,
        SynthesisOverrides::from_openai(&req),
        &state.voices_dir,
        &state.models_dir,
        state.path_policy,
    ) {
        Ok(resolved) => resolved,
        Err(e) => return Ok(json_error(StatusCode::BAD_REQUEST, e)),
    };
    let lease = match state
        .pipelines
        .acquire_pipeline(&resolved.models, state.queue_timeout)
        .await
    {
        Ok(lease) => lease,
        Err(e) => return Ok(json_error(StatusCode::SERVICE_UNAVAILABLE, e)),
    };
    let text = req.input;
    let text_chars = text.chars().count();
    let voice = resolved.voice.clone();
    let language = resolved.language;
    let result = run_buffered_inference(lease, text, resolved).await?;

    match result {
        Ok(audio) => {
            let duration = audio.duration();
            let channels = audio.channels;
            let encoded = match tokio::task::spawn_blocking(move || {
                super::encoding::encode(&audio, response_format)
            })
            .await
            {
                Ok(Ok(encoded)) => encoded,
                Ok(Err(e)) => {
                    error!("Speech encoding failed: {e:#}");
                    return Ok(json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "speech encoding failed",
                    ));
                }
                Err(e) => {
                    error!("Speech encoding task failed: {e}");
                    return Ok(json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "speech encoding task failed",
                    ));
                }
            };
            let builder = add_synthesis_headers(
                Response::builder(),
                voice.as_deref(),
                language,
                text_chars,
                req.seed,
            );
            Ok(builder
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, response_format.content_type())
                .header("x-tts-api", "openai-audio-speech")
                .header("x-tts-response-format", response_format.as_header_value())
                .header("x-tts-duration-s", format!("{duration:.3}"))
                .header("x-tts-sample-rate", encoded.sample_rate.to_string())
                .header("x-tts-channels", channels.to_string())
                .body(Body::from(encoded.bytes))
                .unwrap())
        }
        Err(e) if e.is_cancelled() => Ok(json_error(
            StatusCode::REQUEST_TIMEOUT,
            "TTS inference cancelled",
        )),
        Err(e) => {
            error!("TTS inference failed: {e}");
            Ok(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Inference failed: {e}"),
            ))
        }
    }
}

/// Streams WAV audio sentence-by-sentence as chunked HTTP.
pub(super) async fn tts_stream_handler(
    State(state): State<AppState>,
    Json(req): Json<TtsRequest>,
) -> Result<Response<Body>, StatusCode> {
    if let Err(e) = validate_request_text(&req.text, "text", state.max_text_chars) {
        return Ok(json_error(StatusCode::BAD_REQUEST, e));
    }

    let overrides = SynthesisOverrides::from_tts(&req);
    let resolved = match resolve_synthesis(
        req.voice.as_deref(),
        req.text_language.as_deref(),
        req.refer_wav_path,
        req.prompt_text,
        overrides,
        &state.voices_dir,
        &state.models_dir,
        state.path_policy,
    ) {
        Ok(resolved) => resolved,
        Err(e) => return Ok(json_error(StatusCode::BAD_REQUEST, e)),
    };
    let lease = match state
        .pipelines
        .acquire_pipeline(&resolved.models, state.queue_timeout)
        .await
    {
        Ok(lease) => lease,
        Err(e) => return Ok(json_error(StatusCode::SERVICE_UNAVAILABLE, e)),
    };
    let text = req.text;
    let text_chars = text.chars().count();
    let voice = resolved.voice.clone();
    let language = resolved.language;
    let stream = lease.spawn_stream_cancellable(8, move |pipeline, tx, cancel| {
        pipeline.set_fast_sampling(resolved.fast);
        if let Err(e) = pipeline.preload_speaker_with_options_cancellable(
            &resolved.refer_path,
            &resolved.prompt_text,
            &resolved.options,
            &cancel,
        ) {
            if e.is_cancelled() {
                info!("Streaming TTS cancelled by client during speaker preload");
                return;
            }
            warn!("Failed to preload speaker: {e}");
        }

        let mut header_sent = false;
        for result in pipeline.inference_sentences_with_method_cancellable(
            &text,
            &resolved.refer_path,
            &resolved.prompt_text,
            &resolved.options,
            &resolved.mode,
            resolved.min_sentence_chars,
            resolved.split_method,
            &cancel,
        ) {
            match result {
                Ok(mut audio) => {
                    if resolved.sentence_fade_ms > 0 {
                        audio.fade_in(resolved.sentence_fade_ms);
                        audio.fade_out(resolved.sentence_fade_ms);
                    }
                    if !header_sent {
                        let header = streaming_wav_header(audio.sample_rate, audio.channels);
                        if tx.blocking_send(Ok(header)).is_err() {
                            break;
                        }
                        header_sent = true;
                    }
                    let mut samples = audio.samples;
                    let gap_samples = (resolved.sentence_gap_ms as f32 * audio.sample_rate as f32
                        / 1000.0) as usize
                        * audio.channels as usize;
                    samples.resize(samples.len() + gap_samples, 0.0);
                    if tx.blocking_send(Ok(samples_to_pcm(&samples))).is_err() {
                        break;
                    }
                }
                Err(e) if e.is_cancelled() => {
                    info!("Streaming TTS cancelled by client");
                    break;
                }
                Err(e) => {
                    error!("Sentence inference failed: {e}");
                    let _ = tx.blocking_send(Err(e.to_string()));
                    break;
                }
            }
        }
    });

    let builder = add_synthesis_headers(
        Response::builder(),
        voice.as_deref(),
        language,
        text_chars,
        req.seed,
    );
    Ok(builder
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(header::TRANSFER_ENCODING, "chunked")
        .header("x-tts-streaming", "true")
        .body(Body::from_stream(stream))
        .unwrap())
}

pub(super) async fn tts_handler(
    State(state): State<AppState>,
    Json(req): Json<TtsRequest>,
) -> Result<Response<Body>, StatusCode> {
    if let Err(e) = validate_request_text(&req.text, "text", state.max_text_chars) {
        return Ok(json_error(StatusCode::BAD_REQUEST, e));
    }

    let overrides = SynthesisOverrides::from_tts(&req);
    let resolved = match resolve_synthesis(
        req.voice.as_deref(),
        req.text_language.as_deref(),
        req.refer_wav_path,
        req.prompt_text,
        overrides,
        &state.voices_dir,
        &state.models_dir,
        state.path_policy,
    ) {
        Ok(resolved) => resolved,
        Err(e) => return Ok(json_error(StatusCode::BAD_REQUEST, e)),
    };
    let lease = match state
        .pipelines
        .acquire_pipeline(&resolved.models, state.queue_timeout)
        .await
    {
        Ok(lease) => lease,
        Err(e) => return Ok(json_error(StatusCode::SERVICE_UNAVAILABLE, e)),
    };
    let text = req.text;
    let text_chars = text.chars().count();
    let voice = resolved.voice.clone();
    let language = resolved.language;
    let result = run_buffered_inference(lease, text, resolved).await?;

    match result {
        Ok(audio) => {
            let wav_bytes = audio.to_wav_bytes().map_err(|e| {
                error!("Failed to encode WAV: {e}");
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
            let builder = add_synthesis_headers(
                Response::builder(),
                voice.as_deref(),
                language,
                text_chars,
                req.seed,
            );
            Ok(builder
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "audio/wav")
                .header(
                    header::CONTENT_DISPOSITION,
                    "attachment; filename=\"tts_output.wav\"",
                )
                .header("x-tts-duration-s", format!("{:.3}", audio.duration()))
                .header("x-tts-sample-rate", audio.sample_rate.to_string())
                .header("x-tts-channels", audio.channels.to_string())
                .body(Body::from(wav_bytes))
                .unwrap())
        }
        Err(e) if e.is_cancelled() => Ok(json_error(
            StatusCode::REQUEST_TIMEOUT,
            "TTS inference cancelled",
        )),
        Err(e) => {
            error!("TTS inference failed: {e}");
            Ok(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Inference failed: {e}"),
            ))
        }
    }
}

/// Synthesizes multiple texts and streams one NDJSON result per item.
pub(super) async fn tts_batch_handler(
    State(state): State<AppState>,
    Json(req): Json<TtsBatchRequest>,
) -> Result<Response<Body>, StatusCode> {
    if req.texts.is_empty() {
        return Ok(json_error(StatusCode::BAD_REQUEST, "texts array is empty"));
    }
    if req.texts.len() > state.max_batch_items {
        return Ok(json_error(
            StatusCode::BAD_REQUEST,
            format!(
                "texts exceeds the {} item limit ({} received)",
                state.max_batch_items,
                req.texts.len()
            ),
        ));
    }
    if let Some((index, text)) =
        req.texts.iter().enumerate().find(|(_, text)| {
            validate_request_text(text, "batch item", state.max_text_chars).is_err()
        })
    {
        let error = validate_request_text(text, &format!("texts[{index}]"), state.max_text_chars)
            .expect_err("invalid batch item was selected");
        return Ok(json_error(StatusCode::BAD_REQUEST, error));
    }

    let overrides = SynthesisOverrides::from_batch(&req);
    let resolved = match resolve_synthesis(
        req.voice.as_deref(),
        req.text_language.as_deref(),
        req.refer_wav_path,
        req.prompt_text,
        overrides,
        &state.voices_dir,
        &state.models_dir,
        state.path_policy,
    ) {
        Ok(resolved) => resolved,
        Err(e) => return Ok(json_error(StatusCode::BAD_REQUEST, e)),
    };
    let lease = match state
        .pipelines
        .acquire_pipeline(&resolved.models, state.queue_timeout)
        .await
    {
        Ok(lease) => lease,
        Err(e) => return Ok(json_error(StatusCode::SERVICE_UNAVAILABLE, e)),
    };

    let language_code = resolved.language.code();
    let texts = req.texts;
    let stream = lease.spawn_stream_cancellable(2, move |pipeline, tx, cancel| {
        if let Err(e) = pipeline.preload_speaker_with_options_cancellable(
            &resolved.refer_path,
            &resolved.prompt_text,
            &resolved.options,
            &cancel,
        ) {
            if e.is_cancelled() {
                info!("Batch TTS cancelled by client during speaker preload");
                return;
            }
            warn!("Speaker preload failed: {e}");
        }

        for (idx, text) in texts.iter().enumerate() {
            if cancel.is_cancelled() {
                info!("Batch TTS cancelled by client before item {}", idx + 1);
                break;
            }
            let started = std::time::Instant::now();
            let inference_result = synthesize(pipeline, text, &resolved, &cancel);
            let inference_ms = started.elapsed().as_millis() as u64;

            let item = match inference_result {
                Ok(audio) => {
                    let duration_s = audio.duration();
                    let sample_rate = audio.sample_rate;
                    match audio.to_wav_bytes() {
                        Ok(wav_bytes) => BatchItemResult {
                            index: idx,
                            voice: resolved.voice.clone(),
                            language: language_code,
                            text_chars: text.chars().count(),
                            wav_base64: Some(
                                base64::engine::general_purpose::STANDARD.encode(&wav_bytes),
                            ),
                            error: None,
                            sample_rate,
                            duration_s,
                            inference_ms,
                        },
                        Err(e) => BatchItemResult {
                            index: idx,
                            voice: resolved.voice.clone(),
                            language: language_code,
                            text_chars: text.chars().count(),
                            wav_base64: None,
                            error: Some(format!("WAV encode failed: {e}")),
                            sample_rate: 0,
                            duration_s: 0.0,
                            inference_ms,
                        },
                    }
                }
                Err(e) if e.is_cancelled() => {
                    info!("Batch TTS cancelled by client during item {}", idx + 1);
                    break;
                }
                Err(e) => BatchItemResult {
                    index: idx,
                    voice: resolved.voice.clone(),
                    language: language_code,
                    text_chars: text.chars().count(),
                    wav_base64: None,
                    error: Some(e.to_string()),
                    sample_rate: 0,
                    duration_s: 0.0,
                    inference_ms,
                },
            };

            let mut line = serde_json::to_vec(&item).unwrap_or_default();
            line.push(b'\n');
            let duration_s = item.duration_s;
            if tx.blocking_send(Ok(line)).is_err() {
                break;
            }
            info!(
                "batch[{}/{}] done: {:.0}ms, {:.2}s audio",
                idx + 1,
                texts.len(),
                inference_ms,
                duration_s
            );
        }
    });

    let mut builder = Response::builder();
    if let Some(seed) = req.seed {
        builder = builder.header("x-tts-seed", seed.to_string());
    }
    Ok(builder
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(header::TRANSFER_ENCODING, "chunked")
        .body(Body::from_stream(stream))
        .unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn unsupported_languages_and_bigvgan_return_bad_request() {
        let temp = tempfile::tempdir().unwrap();
        let voice = temp.path().join("demo");
        std::fs::create_dir(&voice).unwrap();
        std::fs::write(
            voice.join("voice.json"),
            r#"{"bigvganModel":"unused.safetensors"}"#,
        )
        .unwrap();
        let mut state = AppState::for_test();
        state.voices_dir = std::sync::Arc::new(temp.path().to_path_buf());
        for (request, message) in [
            (
                serde_json::json!({"text":"hello","text_language":"ja"}),
                "text_language",
            ),
            (
                serde_json::json!({"text":"hello","prompt_language":"ko"}),
                "prompt_language",
            ),
            (
                serde_json::json!({"text":"hello","text_language":"yue"}),
                "auto (zh/en)",
            ),
            (
                serde_json::json!({"text":"hello","voice":"demo"}),
                "External BigVGAN paths are unsupported",
            ),
        ] {
            let request = serde_json::from_value(request).unwrap();
            let response = tts_handler(State(state.clone()), Json(request))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            assert!(std::str::from_utf8(&body).unwrap().contains(message));
        }
    }

    #[test]
    fn shared_synthesis_preserves_mode_split_and_option_dispatch() {
        let temp = tempfile::tempdir().unwrap();
        let reference = temp.path().join("ref.wav");
        std::fs::write(&reference, b"resolution only checks file existence").unwrap();
        let mut settings = resolve_synthesis(
            None,
            None,
            Some(reference.to_string_lossy().into_owned()),
            Some("hello".into()),
            SynthesisOverrides::default(),
            temp.path(),
            temp.path(),
            Default::default(),
        )
        .unwrap();
        settings.mode = "plain".into();
        let mut pipeline =
            Pipeline::new(gpt_sovits_rs::Config::builder().with_device("cpu").build()).unwrap();
        let active = CancelToken::new();
        for (split, expected) in [
            (false, "GPT model not loaded"),
            (true, "SoVITS model not loaded"),
        ] {
            settings.split_sentences = split;
            let error = synthesize(&mut pipeline, "hello", &settings, &active).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
        let cancelled = CancelToken::new();
        cancelled.cancel();
        for split in [false, true] {
            settings.split_sentences = split;
            let error = synthesize(&mut pipeline, "hello", &settings, &cancelled).unwrap_err();
            assert!(error.is_cancelled(), "split={split}: {error}");
        }
        settings.sentence_gap_ms = 10_001;
        let error = synthesize(&mut pipeline, "hello", &settings, &active).unwrap_err();
        assert!(error.to_string().contains("sentence_gap_ms"));
        settings.options.max_tokens = 0;
        for split in [false, true] {
            settings.split_sentences = split;
            let error = synthesize(&mut pipeline, "hello", &settings, &active).unwrap_err();
            assert!(error.to_string().contains("max_tokens"));
        }
    }

    #[test]
    fn text_limit_counts_unicode_characters() {
        assert!(validate_request_text("你好", "text", 2).is_ok());
        let error = validate_request_text("你好呀", "text", 2).unwrap_err();
        assert!(error.contains("2 character limit"));
        assert!(error.contains("3 received"));
    }

    #[test]
    fn text_limit_still_rejects_empty_input() {
        assert!(validate_request_text("  ", "text", 10).is_err());
    }
}
