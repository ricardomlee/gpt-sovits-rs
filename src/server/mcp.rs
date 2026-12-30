//! Built-in Streamable HTTP Model Context Protocol (MCP) endpoint (`POST /mcp`).
//!
//! Shares authentication (`GPT_SOVITS_API_KEY`), voice discovery, warmup, and
//! serialized synthesis with the REST endpoints without external runtimes.

use super::handlers::{run_buffered_inference, validate_request_text};
use super::lifecycle::{VoicesQuery, voice_list, warm_voice};
use super::request::{SynthesisOverrides, resolve_synthesis};
use super::response::SpeechOutputFormat;
use super::state::AppState;
use axum::{
    body::Body,
    extract::{Path, State},
    http::{HeaderMap, StatusCode, header},
    response::Response,
};
use base64::Engine as _;
use rand::RngCore;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tracing::error;

const SUPPORTED_PROTOCOL_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
const MAX_CACHED_CLIPS: usize = 16;
const MAX_CACHED_BYTES: usize = 32 * 1024 * 1024;
const MAX_INLINE_AUDIO_BYTES: usize = 8 * 1024 * 1024;

const SERVER_INSTRUCTIONS: &str = "GPT-SoVITS-RS provides local neural voice cloning and TTS for \
Chinese (zh), English (en), and mixed (auto) text. Call `list_voices` or `check_service` to \
inspect configured voices and model sample rates, `warmup_voice` to preload a voice, and \
`synthesize_speech` to generate WAV, MP3, Opus, or PCM audio (returned via a temporary \
`/mcp/audio/<id>.<ext>` download path, or inline base64 when `inline_audio: true`). Omit \
`voice` when only one voice is configured. Before synthesizing, strip Markdown/code blocks, \
rewrite dates/times/currency into spoken words, and pin ambiguous Mandarin polyphones as \
`字[pinyin+tone]` (e.g. `重[chong2]新`, `行[hang2]长`).";

#[derive(Clone, Default)]
pub(super) struct McpAudioStore {
    inner: Arc<Mutex<AudioStoreInner>>,
}

#[derive(Default)]
struct AudioStoreInner {
    clips: VecDeque<StoredClip>,
    total_bytes: usize,
}

#[derive(Clone)]
struct StoredClip {
    key: String,
    content_type: &'static str,
    bytes: Arc<[u8]>,
}

impl McpAudioStore {
    pub(super) fn insert(&self, format: SpeechOutputFormat, bytes: Vec<u8>) -> Option<String> {
        let len = bytes.len();
        if len == 0 || len > MAX_CACHED_BYTES {
            return None;
        }
        let mut id = [0u8; 16];
        rand::rng().fill_bytes(&mut id);
        let ext = match format {
            SpeechOutputFormat::Wav => "wav",
            SpeechOutputFormat::Pcm => "pcm",
            SpeechOutputFormat::Mp3 => "mp3",
            SpeechOutputFormat::Opus => "opus",
        };
        let key = format!("{}.{ext}", hex_lower(&id));
        let clip = StoredClip {
            key: key.clone(),
            content_type: format.content_type(),
            bytes: bytes.into(),
        };

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while guard.clips.len() >= MAX_CACHED_CLIPS
            || guard.total_bytes.saturating_add(len) > MAX_CACHED_BYTES
        {
            let Some(oldest) = guard.clips.pop_front() else {
                break;
            };
            guard.total_bytes = guard.total_bytes.saturating_sub(oldest.bytes.len());
        }
        guard.total_bytes += len;
        guard.clips.push_back(clip);
        Some(key)
    }

    pub(super) fn get(&self, key: &str) -> Option<(&'static str, Arc<[u8]>)> {
        if !is_valid_clip_key(key) {
            return None;
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .clips
            .iter()
            .find(|clip| clip.key == key)
            .map(|clip| (clip.content_type, Arc::clone(&clip.bytes)))
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_valid_clip_key(key: &str) -> bool {
    let Some((stem, ext)) = key.split_once('.') else {
        return false;
    };
    stem.len() == 32
        && stem.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && matches!(ext, "wav" | "mp3" | "opus" | "pcm")
}

/// Reject cross-site browser origins to protect localhost MCP endpoints against
/// DNS rebinding while permitting non-browser clients (which omit `Origin`).
fn is_allowed_origin(headers: &HeaderMap) -> bool {
    let Some(raw) = headers.get(header::ORIGIN) else {
        return true;
    };
    let Ok(origin) = raw.to_str() else {
        return false;
    };
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    let Some(authority) = rest else {
        return false;
    };
    if authority.contains('/') || authority.contains('@') {
        return false;
    }
    let host = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_bracket.split_once(']') else {
            return false;
        };
        if !tail.is_empty() && !tail.starts_with(':') {
            return false;
        }
        ipv6
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn json_response(status: StatusCode, body: Value) -> Response<Body> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn json_rpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn json_rpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "check_service",
            "description": "Check GPT-SoVITS-RS readiness, queue/cache status, and configured voices.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "idempotentHint": true,
                "openWorldHint": false
            }
        },
        {
            "name": "list_voices",
            "description": "List available voice profiles with detected model version and native sample rate.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "idempotentHint": true,
                "openWorldHint": false
            }
        },
        {
            "name": "warmup_voice",
            "description": "Preload a voice's model weights and reference speaker features into the pipeline cache.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "voice": {
                        "type": "string",
                        "description": "Optional voice ID from list_voices. Omit when only one voice is configured."
                    }
                },
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        },
        {
            "name": "synthesize_speech",
            "description": "Synthesize speech in Chinese (zh), English (en), or mixed text (auto) as WAV, MP3, Opus, or PCM. Stores the clip temporarily at `/mcp/audio/<id>.<ext>` and optionally returns inline base64 audio.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Spoken text to synthesize. Strip Markdown/code, expand dates/times/currency into spoken words, and pin ambiguous Mandarin polyphones as 字[pinyin+tone]."
                    },
                    "voice": {
                        "type": "string",
                        "description": "Optional voice ID from list_voices. Omit to auto-select when only one voice is configured."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["wav", "mp3", "opus", "pcm"],
                        "description": "Audio format (default: wav)."
                    },
                    "language": {
                        "type": "string",
                        "enum": ["auto", "zh", "en"],
                        "description": "Optional text language override (auto, zh, or en)."
                    },
                    "speed": {
                        "type": "number",
                        "minimum": 0.25,
                        "maximum": 4.0,
                        "description": "Optional speaking rate multiplier (0.25 to 4.0)."
                    },
                    "fast": {
                        "type": "boolean",
                        "description": "Optional low-latency fast sampling for v3, v4, and v5 models (may change timbre; ignored on v2)."
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional non-negative integer seed for reproducible synthesis."
                    },
                    "inline_audio": {
                        "type": "boolean",
                        "description": "When true, also include MCP base64 audio content in the tool result (default: false)."
                    }
                },
                "required": ["text"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            }
        }
    ])
}

pub(super) async fn mcp_get_handler() -> Response<Body> {
    Response::builder()
        .status(StatusCode::METHOD_NOT_ALLOWED)
        .header(header::ALLOW, "POST, DELETE")
        .body(Body::from(
            "Stateless Streamable HTTP MCP endpoint; send JSON-RPC requests via POST /mcp.",
        ))
        .unwrap()
}

pub(super) async fn mcp_delete_handler(headers: HeaderMap) -> Response<Body> {
    if !is_allowed_origin(&headers) {
        return json_response(
            StatusCode::FORBIDDEN,
            json_rpc_error(Value::Null, -32000, "Forbidden Origin header"),
        );
    }
    Response::builder()
        .status(StatusCode::NO_CONTENT)
        .body(Body::empty())
        .unwrap()
}

pub(super) async fn mcp_audio_handler(
    State(state): State<AppState>,
    Path(clip): Path<String>,
) -> Response<Body> {
    let Some((content_type, bytes)) = state.mcp_audio.get(&clip) else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"error": "MCP audio clip not found or evicted"}).to_string(),
            ))
            .unwrap();
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(bytes.to_vec()))
        .unwrap()
}

pub(super) async fn mcp_post_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response<Body> {
    if !is_allowed_origin(&headers) {
        return json_response(
            StatusCode::FORBIDDEN,
            json_rpc_error(Value::Null, -32000, "Forbidden Origin header"),
        );
    }
    let message: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(err) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json_rpc_error(Value::Null, -32700, format!("Parse error: {err}")),
            );
        }
    };
    let Some(obj) = message.as_object() else {
        return json_response(
            StatusCode::BAD_REQUEST,
            json_rpc_error(Value::Null, -32600, "Invalid Request"),
        );
    };

    let id = obj.get("id").cloned();
    let is_notification = id.is_none();
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return if is_notification {
            Response::builder()
                .status(StatusCode::ACCEPTED)
                .body(Body::empty())
                .unwrap()
        } else {
            json_response(
                StatusCode::OK,
                json_rpc_error(
                    id.unwrap_or(Value::Null),
                    -32600,
                    "Invalid Request: missing method",
                ),
            )
        };
    };

    if matches!(
        method,
        "notifications/initialized" | "notifications/cancelled"
    ) || is_notification
    {
        return Response::builder()
            .status(StatusCode::ACCEPTED)
            .body(Body::empty())
            .unwrap();
    }

    let request_id = id.unwrap_or(Value::Null);
    let params = obj.get("params");

    let reply = match method {
        "initialize" => {
            let requested = params
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let protocol_version = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
                requested
            } else {
                SUPPORTED_PROTOCOL_VERSIONS[0]
            };
            json_rpc_result(
                request_id,
                json!({
                    "protocolVersion": protocol_version,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "gpt-sovits-rs",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": SERVER_INSTRUCTIONS,
                }),
            )
        }
        "ping" => json_rpc_result(request_id, json!({})),
        "tools/list" => json_rpc_result(request_id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(&state, request_id, params).await,
        other => json_rpc_error(request_id, -32601, format!("Method not found: {other}")),
    };

    json_response(StatusCode::OK, reply)
}

async fn handle_tool_call(state: &AppState, id: Value, params: Option<&Value>) -> Value {
    let Some(name) = params
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return json_rpc_error(id, -32602, "Invalid params: missing tool name");
    };
    let args = params
        .and_then(|p| p.get("arguments"))
        .cloned()
        .unwrap_or_else(|| json!({}));

    let outcome = match name {
        "check_service" => tool_check_service(state).await,
        "list_voices" => tool_list_voices(state).await,
        "warmup_voice" => tool_warmup_voice(state, args).await,
        "synthesize_speech" => tool_synthesize_speech(state, args).await,
        other => return json_rpc_error(id, -32602, format!("Unknown tool: {other}")),
    };

    match outcome {
        Ok(content) => json_rpc_result(id, json!({ "content": content })),
        Err(message) => json_rpc_result(
            id,
            json!({
                "content": [{ "type": "text", "text": message }],
                "isError": true,
            }),
        ),
    }
}

async fn load_voices_detailed(state: &AppState) -> Result<Value, String> {
    let state = state.clone();
    tokio::task::spawn_blocking(move || voice_list(&state, VoicesQuery { models: true }))
        .await
        .map_err(|e| format!("Failed to list voices: {e}"))?
}

fn format_voices_summary(data: &Value) -> String {
    let voices = data["voices"].as_array().cloned().unwrap_or_default();
    if voices.is_empty() {
        return "No voices configured.".to_string();
    }
    let models = data.get("models").and_then(Value::as_object);
    let single = voices.len() == 1;
    voices
        .iter()
        .filter_map(Value::as_str)
        .map(|id| {
            let mut details = Vec::new();
            if let Some(info) = models.and_then(|m| m.get(id)) {
                if let Some(ver) = info.get("version").and_then(Value::as_str) {
                    details.push(ver.to_string());
                }
                if let Some(rate) = info.get("sample_rate").and_then(Value::as_u64) {
                    details.push(format!("{rate} Hz"));
                }
            }
            if single {
                details.push("auto-selected".to_string());
            }
            if details.is_empty() {
                format!("- {id}")
            } else {
                format!("- {id} ({})", details.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

async fn resolve_voice_id(state: &AppState, requested: Option<&str>) -> Result<String, String> {
    if let Some(voice) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(voice.to_string());
    }
    let data = load_voices_detailed(state).await?;
    let voices: Vec<&str> = data["voices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    match voices.as_slice() {
        [only] => Ok((*only).to_string()),
        [] => Err("No voices are configured on this server. Check --voices-dir.".to_string()),
        many => Err(format!(
            "Multiple voices are available ({}). Pass the `voice` parameter.",
            many.join(", ")
        )),
    }
}

async fn tool_check_service(state: &AppState) -> Result<Vec<Value>, String> {
    let pipeline = state.pipelines.status().await;
    let voices = load_voices_detailed(state).await?;
    let voice_count = voices["voices"].as_array().map_or(0, Vec::len);
    let summary = format!(
        "Status: {} (busy={}, queued={}, cached_pipelines={}/{})\nLimits: max_text_chars={}, queue_timeout_seconds={}\nVoices ({voice_count}):\n{}",
        if pipeline.stopping {
            "stopping"
        } else {
            "ready"
        },
        pipeline.busy,
        pipeline.queued_requests,
        pipeline.cached,
        pipeline.capacity,
        state.max_text_chars,
        state.queue_timeout.as_secs(),
        format_voices_summary(&voices),
    );
    Ok(vec![json!({ "type": "text", "text": summary })])
}

async fn tool_list_voices(state: &AppState) -> Result<Vec<Value>, String> {
    let voices = load_voices_detailed(state).await?;
    let count = voices["voices"].as_array().map_or(0, Vec::len);
    let text = format!(
        "Available voices ({count}):\n{}",
        format_voices_summary(&voices)
    );
    Ok(vec![json!({ "type": "text", "text": text })])
}

#[derive(Deserialize, Default)]
struct WarmupArgs {
    voice: Option<String>,
}

async fn tool_warmup_voice(state: &AppState, raw_args: Value) -> Result<Vec<Value>, String> {
    let args: WarmupArgs =
        serde_json::from_value(raw_args).map_err(|e| format!("Invalid arguments: {e}"))?;
    let voice = resolve_voice_id(state, args.voice.as_deref()).await?;
    warm_voice(state, &voice).await?;
    Ok(vec![json!({
        "type": "text",
        "text": format!("Voice '{voice}' is loaded and warmed.")
    })])
}

#[derive(Deserialize)]
struct SynthesizeArgs {
    text: String,
    voice: Option<String>,
    format: Option<String>,
    language: Option<String>,
    speed: Option<f32>,
    #[serde(default)]
    fast: bool,
    seed: Option<u64>,
    #[serde(default)]
    inline_audio: bool,
}

async fn tool_synthesize_speech(state: &AppState, raw_args: Value) -> Result<Vec<Value>, String> {
    let args: SynthesizeArgs =
        serde_json::from_value(raw_args).map_err(|e| format!("Invalid arguments: {e}"))?;
    validate_request_text(&args.text, "text", state.max_text_chars)?;
    let format = SpeechOutputFormat::parse(args.format.as_deref())?;
    let voice = resolve_voice_id(state, args.voice.as_deref()).await?;

    let overrides = SynthesisOverrides {
        fast: args.fast,
        seed: args.seed,
        speed: args.speed,
        ..Default::default()
    };
    let resolved = resolve_synthesis(
        Some(&voice),
        args.language.as_deref(),
        None,
        None,
        overrides,
        &state.voices_dir,
        &state.models_dir,
        state.path_policy,
    )?;
    let lease = state
        .pipelines
        .acquire_pipeline(&resolved.models, state.queue_timeout)
        .await?;

    let inference = run_buffered_inference(lease, args.text, resolved)
        .await
        .map_err(|status| format!("Inference task failed (HTTP {})", status.as_u16()))?;

    let audio = match inference {
        Ok(audio) => audio,
        Err(err) if err.is_cancelled() => return Err("TTS inference cancelled".to_string()),
        Err(err) => {
            error!("MCP TTS inference failed: {err}");
            return Err(format!("Inference failed: {err}"));
        }
    };

    let duration_s = audio.duration();
    let encoded = tokio::task::spawn_blocking(move || super::encoding::encode(&audio, format))
        .await
        .map_err(|e| format!("Speech encoding task failed: {e}"))?
        .map_err(|e| format!("Speech encoding failed: {e:#}"))?;

    let byte_len = encoded.bytes.len();
    let sample_rate = encoded.sample_rate;
    let inline_bytes = if args.inline_audio && byte_len <= MAX_INLINE_AUDIO_BYTES {
        Some(encoded.bytes.clone())
    } else {
        None
    };
    let inline_skipped = args.inline_audio && inline_bytes.is_none();
    let clip_key = state.mcp_audio.insert(format, encoded.bytes);

    let mut meta = json!({
        "voice": voice,
        "format": format.as_header_value(),
        "content_type": format.content_type(),
        "duration_s": (duration_s * 1000.0).round() / 1000.0,
        "sample_rate": sample_rate,
        "bytes": byte_len,
    });
    if let Some(key) = clip_key {
        meta["audio_path"] = Value::String(format!("/mcp/audio/{key}"));
    }
    if inline_skipped {
        meta["inline_audio_note"] = Value::String(format!(
            "Skipped inline base64 because audio exceeds {MAX_INLINE_AUDIO_BYTES} bytes; fetch audio_path instead."
        ));
    }

    let mut content = vec![json!({
        "type": "text",
        "text": serde_json::to_string_pretty(&meta).unwrap_or_else(|_| meta.to_string()),
    })];
    if let Some(bytes) = inline_bytes {
        content.push(json!({
            "type": "audio",
            "data": base64::engine::general_purpose::STANDARD.encode(bytes),
            "mimeType": format.content_type(),
        }));
    }
    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn origin_guard_allows_loopback_and_omitted_origin_only() {
        let empty = HeaderMap::new();
        assert!(is_allowed_origin(&empty));

        for valid in [
            "http://localhost",
            "http://localhost:9880",
            "https://127.0.0.1:9880",
            "http://[::1]:3000",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(header::ORIGIN, HeaderValue::from_str(valid).unwrap());
            assert!(is_allowed_origin(&headers), "expected allowed: {valid}");
        }

        for invalid in [
            "https://evil.example",
            "http://127.0.0.1.evil.example",
            "http://user@127.0.0.1:9880",
            "http://localhost/path",
            "file://localhost",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(header::ORIGIN, HeaderValue::from_str(invalid).unwrap());
            assert!(!is_allowed_origin(&headers), "expected rejected: {invalid}");
        }
    }

    #[test]
    fn audio_store_enforces_key_format_and_capacity_bounds() {
        let store = McpAudioStore::default();
        assert!(store.get("../etc/passwd").is_none());
        assert!(store.get("short.wav").is_none());

        let mut keys = Vec::new();
        for i in 0..(MAX_CACHED_CLIPS + 3) {
            let key = store
                .insert(SpeechOutputFormat::Wav, vec![i as u8; 64])
                .unwrap();
            keys.push(key);
        }
        assert!(store.get(&keys[0]).is_none());
        assert!(store.get(&keys[2]).is_none());
        let (ct, data) = store.get(keys.last().unwrap()).unwrap();
        assert_eq!(ct, "audio/wav");
        assert_eq!(data.len(), 64);
    }

    #[tokio::test]
    async fn mcp_protocol_handles_initialize_notifications_tools_and_errors() {
        let state = AppState::for_test();

        // Initialize negotiates protocol version and exposes instructions.
        let init_resp = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from(
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": { "protocolVersion": "2025-03-26" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(init_resp.status(), StatusCode::OK);
        let init_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(init_resp.into_body(), 16_384)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(init_body["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init_body["result"]["serverInfo"]["name"], "gpt-sovits-rs");
        assert!(
            init_body["result"]["instructions"]
                .as_str()
                .unwrap()
                .contains("synthesize_speech")
        );

        // Notifications return 202 Accepted with empty body.
        let notif_resp = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from(
                json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
            ),
        )
        .await;
        assert_eq!(notif_resp.status(), StatusCode::ACCEPTED);

        // tools/list returns all four built-in tools.
        let list_resp = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from(
                json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }).to_string(),
            ),
        )
        .await;
        let list_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(list_resp.into_body(), 16_384)
                .await
                .unwrap(),
        )
        .unwrap();
        let names: Vec<&str> = list_body["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(
            names,
            [
                "check_service",
                "list_voices",
                "warmup_voice",
                "synthesize_speech"
            ]
        );

        // Unknown tool returns JSON-RPC invalid params error (-32602).
        let bad_tool = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from(
                json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": { "name": "does_not_exist", "arguments": {} }
                })
                .to_string(),
            ),
        )
        .await;
        let bad_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(bad_tool.into_body(), 16_384)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(bad_body["error"]["code"], -32602);

        // Malformed JSON returns 400 with Parse error (-32700).
        let bad_json = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from_static(b"{not-json"),
        )
        .await;
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);

        // Cross-site Origin returns 403 Forbidden.
        let mut bad_origin = HeaderMap::new();
        bad_origin.insert(
            header::ORIGIN,
            HeaderValue::from_static("https://evil.example"),
        );
        let forbidden = mcp_post_handler(
            State(state),
            bad_origin,
            axum::body::Bytes::from(json!({"jsonrpc":"2.0","id":4,"method":"ping"}).to_string()),
        )
        .await;
        assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn check_service_list_voices_and_audio_fetch_work_without_models() {
        let root = tempfile::tempdir().unwrap();
        let voice_dir = root.path().join("demo");
        std::fs::create_dir(&voice_dir).unwrap();
        std::fs::write(voice_dir.join("voice.json"), "{}").unwrap();

        let mut state = AppState::for_test();
        state.voices_dir = root.path().to_owned().into();
        state.models_dir = root.path().to_owned().into();

        let check_resp = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from(
                json!({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": { "name": "check_service", "arguments": {} }
                })
                .to_string(),
            ),
        )
        .await;
        let check_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(check_resp.into_body(), 16_384)
                .await
                .unwrap(),
        )
        .unwrap();
        let text = check_body["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Status: ready"), "{text}");
        assert!(text.contains("- demo (auto-selected)"), "{text}");

        // Invalid language fails cleanly with isError: true before inference.
        let bad_lang = mcp_post_handler(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from(
                json!({
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "synthesize_speech",
                        "arguments": { "text": "hello", "language": "ja" }
                    }
                })
                .to_string(),
            ),
        )
        .await;
        let bad_lang_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(bad_lang.into_body(), 16_384)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(bad_lang_body["result"]["isError"], true);
        assert!(
            bad_lang_body["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("text_language")
        );

        // Cached audio clip serves via GET /mcp/audio/{clip}.
        let key = state
            .mcp_audio
            .insert(SpeechOutputFormat::Mp3, b"ID3-test".to_vec())
            .unwrap();
        let clip_resp = mcp_audio_handler(State(state.clone()), Path(key)).await;
        assert_eq!(clip_resp.status(), StatusCode::OK);
        assert_eq!(clip_resp.headers()[header::CONTENT_TYPE], "audio/mpeg");
        let clip_bytes = axum::body::to_bytes(clip_resp.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(clip_bytes.as_ref(), b"ID3-test");

        let missing = mcp_audio_handler(State(state), Path("missing.mp3".to_string())).await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }
}
