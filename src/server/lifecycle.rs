use super::request::{SynthesisOverrides, resolve_synthesis};
use super::response::json_error;
use super::shutdown::Shutdown;
use super::state::AppState;
use axum::{
    Json,
    body::Body,
    extract::{Query, State},
    http::{StatusCode, header},
    response::Response,
};
use gpt_sovits_rs::voice::{LoadedVoiceProfile, list_voice_profiles};

pub(super) async fn health_handler(State(shutdown): State<Shutdown>) -> (StatusCode, &'static str) {
    if shutdown.is_stopping() {
        (StatusCode::SERVICE_UNAVAILABLE, "STOPPING")
    } else {
        (StatusCode::OK, "OK")
    }
}

pub(super) async fn status_handler(
    State(state): State<AppState>,
) -> Result<Response<Body>, StatusCode> {
    let pipeline = state.pipelines.status().await;
    let body = serde_json::json!({
        "status": if pipeline.stopping { "stopping" } else { "ready" },
        "cached_pipelines": pipeline.cached,
        "pipeline_cache_capacity": pipeline.capacity,
        "pipeline_cache_hits": pipeline.cache_hits,
        "pipeline_cache_misses": pipeline.cache_misses,
        "pipeline_evictions": pipeline.evictions,
        "queued_requests": pipeline.queued_requests,
        "busy": pipeline.busy,
        "gpu_inference_serialized": true,
        "max_text_chars": state.max_text_chars,
        "max_batch_items": state.max_batch_items,
        "queue_timeout_seconds": state.queue_timeout.as_secs(),
    });
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap())
}

#[derive(serde::Deserialize)]
pub(super) struct WarmupRequest {
    voice: String,
}

pub(super) async fn warm_voice(state: &AppState, voice: &str) -> Result<(), String> {
    let voice = voice.trim();
    if voice.is_empty() {
        return Err("voice must not be empty".to_string());
    }

    let resolved = resolve_synthesis(
        Some(voice),
        None,
        None,
        None,
        SynthesisOverrides::default(),
        &state.voices_dir,
        &state.models_dir,
        state.path_policy,
    )?;
    let lease = state
        .pipelines
        .acquire_pipeline(&resolved.models, state.queue_timeout)
        .await?;
    lease
        .spawn(move |pipeline| {
            pipeline
                .preload_speaker_with_options(
                    &resolved.refer_path,
                    &resolved.prompt_text,
                    &resolved.options,
                )
                .map_err(|e| format!("Warmup failed: {e}"))
        })
        .await
        .map_err(|e| format!("Warmup task failed: {e}"))?
}

pub(super) async fn warmup_handler(
    State(state): State<AppState>,
    Json(req): Json<WarmupRequest>,
) -> Result<Response<Body>, StatusCode> {
    let voice = req.voice.trim();
    match warm_voice(&state, voice).await {
        Ok(()) => {
            let body = serde_json::json!({ "status": "ready", "voice": voice });
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap())
        }
        Err(e) => Ok(json_error(
            if state.pipelines.shutdown.is_stopping() {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::BAD_REQUEST
            },
            e,
        )),
    }
}

#[derive(serde::Deserialize, Default)]
pub(super) struct VoicesQuery {
    #[serde(default)]
    pub(super) models: bool,
}

pub(super) fn voice_list(
    state: &AppState,
    query: VoicesQuery,
) -> Result<serde_json::Value, String> {
    let voices = list_voice_profiles(&state.voices_dir)?;
    if !query.models {
        return Ok(serde_json::json!({ "voices": voices }));
    }
    // Several voices can share a model. Inspect its header once per request,
    // without entering the inference queue or returning local paths.
    let mut cache = std::collections::HashMap::new();
    let mut models = serde_json::Map::new();
    for name in &voices {
        let Ok(voice) = LoadedVoiceProfile::load(name, &state.voices_dir) else {
            continue;
        };
        let paths = voice.model_paths(&state.models_dir);
        let Some(path) = state.pipelines.sovits_path(&paths) else {
            continue;
        };
        let info = cache
            .entry(path)
            .or_insert_with_key(|path| crate::model_info::read_header(path).ok()?.acoustic);
        if let Some(model) = info {
            models.insert(name.clone(), serde_json::json!(model));
        }
    }
    Ok(serde_json::json!({ "voices": voices, "models": models }))
}

pub(super) async fn voices_handler(
    State(state): State<AppState>,
    Query(query): Query<VoicesQuery>,
) -> Result<Response<Body>, StatusCode> {
    let result = tokio::task::spawn_blocking(move || voice_list(&state, query))
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    match result {
        Ok(body) => Ok(Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()),
        Err(e) => Ok(json_error(StatusCode::INTERNAL_SERVER_ERROR, e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_metadata_is_opt_in_and_uses_the_bound_weights_without_loading_a_pipeline() {
        let root = tempfile::tempdir().unwrap();
        let mut state = AppState::for_test();
        state.models_dir = root.path().to_owned().into();
        state.voices_dir = root.path().to_owned().into();
        let cases = [
            (
                "legacy",
                serde_json::json!({"dec.conv_pre.weight":{"shape":[512]}}),
            ),
            (
                "plus",
                serde_json::json!({"dec.conv_pre.weight":{"shape":[768]}, "sv_emb.weight":{},
                "__metadata__":{"model_version":"v2Pro"}}),
            ),
            (
                "turbo",
                serde_json::json!({"cfm.estimator.proj_out.weight":{}, "vocoder.v5turbo.conv_pre.weight":{}}),
            ),
            ("unknown", serde_json::json!({})),
        ];
        for (id, header) in cases {
            let dir = root.path().join(id);
            std::fs::create_dir(&dir).unwrap();
            let data = serde_json::to_vec(&header).unwrap();
            std::fs::write(
                dir.join("model.bin"),
                [(data.len() as u64).to_le_bytes().as_slice(), &data].concat(),
            )
            .unwrap();
            std::fs::write(
                dir.join("voice.json"),
                serde_json::json!({"sovits_model":format!("{id}/model.bin")}).to_string(),
            )
            .unwrap();
        }
        let plain = voice_list(&state, VoicesQuery::default()).unwrap();
        assert_eq!(
            plain,
            serde_json::json!({"voices":["legacy","plus","turbo","unknown"]})
        );
        let detailed = voice_list(&state, VoicesQuery { models: true }).unwrap();
        assert_eq!(plain["voices"], detailed["voices"]);
        assert_eq!(
            detailed["models"],
            serde_json::json!({
                "legacy": {"version":"v2","sample_rate":32000},
                "plus": {"version":"v2ProPlus","sample_rate":32000},
                "turbo": {"version":"v5turbo","sample_rate":48000}
            })
        );
    }

    #[tokio::test]
    async fn stopping_is_reflected_in_health_and_status() {
        let state = AppState::for_test();
        let shutdown = state.pipelines.shutdown.clone();
        assert_eq!(
            health_handler(State(shutdown.clone())).await,
            (StatusCode::OK, "OK")
        );
        shutdown.begin(std::time::Duration::from_secs(1));
        assert_eq!(
            health_handler(State(shutdown)).await,
            (StatusCode::SERVICE_UNAVAILABLE, "STOPPING")
        );
        let response = status_handler(State(state)).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["status"], "stopping");
    }
}
