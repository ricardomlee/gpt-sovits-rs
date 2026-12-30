//! HTTP API server using Axum.

use axum::{
    Router, middleware,
    routing::{get, post},
};
use gpt_sovits_rs::Config;
use std::{
    net::{IpAddr, SocketAddr, TcpListener},
    sync::Arc,
};
use tower_http::trace::TraceLayer;
use tracing::info;

mod audio;
mod auth;
mod encoding;
mod handlers;
mod lifecycle;
mod mcp;
mod pipeline_registry;
#[cfg(all(test, unix))]
mod process_tests;
mod request;
mod response;
mod shutdown;
mod state;
mod ui;

use handlers::{openai_speech_handler, tts_batch_handler, tts_handler, tts_stream_handler};
use lifecycle::{health_handler, status_handler, voices_handler, warm_voice, warmup_handler};
use pipeline_registry::PipelineRegistry;
use shutdown::Shutdown;
use state::AppState;

fn print_server_ready(addr: SocketAddr, max_cached_pipelines: usize, auth_enabled: bool) {
    println!("HTTP server started at http://{addr}");
    println!(
        "Model pipeline cache: {} entr{}",
        max_cached_pipelines.max(1),
        if max_cached_pipelines.max(1) == 1 {
            "y"
        } else {
            "ies"
        }
    );
    println!(
        "API authentication: {}",
        if auth_enabled {
            "enabled (Authorization: Bearer via GPT_SOVITS_API_KEY)"
        } else {
            "disabled"
        }
    );
    println!();
    println!("Endpoints:");
    println!("  GET  /              - Local web workbench");
    println!("  GET  /health        - Health check");
    println!("  GET  /status        - Runtime and model-cache status");
    println!("  POST /warmup        - Load and warm one voice");
    println!("  GET  /voices        - List available voice profiles");
    println!("  POST /tts           - Single text -> audio/wav");
    println!("  POST /tts/stream    - Single text -> streaming audio/wav");
    println!("  POST /tts/batch     - Multiple texts -> NDJSON stream");
    println!("  POST /v1/audio/speech - OpenAI-compatible speech endpoint");
    println!("  POST /mcp           - Streamable HTTP MCP endpoint");
}

fn build_router(state: AppState, api_key: Option<auth::ApiKey>) -> Router {
    let protected = Router::new()
        .route("/tts", post(tts_handler))
        .route("/tts/stream", post(tts_stream_handler))
        .route("/tts/batch", post(tts_batch_handler))
        .route("/v1/audio/speech", post(openai_speech_handler))
        .route(
            "/mcp",
            post(mcp::mcp_post_handler)
                .get(mcp::mcp_get_handler)
                .delete(mcp::mcp_delete_handler),
        )
        .route("/mcp/audio/{clip}", get(mcp::mcp_audio_handler))
        .route("/status", get(status_handler))
        .route("/warmup", post(warmup_handler))
        .route("/voices", get(voices_handler))
        .route_layer(middleware::from_fn_with_state(
            api_key,
            auth::require_bearer_auth,
        ));

    Router::new()
        .route("/", get(ui::workbench_handler))
        .route("/index.html", get(ui::workbench_handler))
        .route("/health", get(health_handler))
        .merge(protected)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

fn bind_listener(host: IpAddr, port: u16) -> Result<TcpListener, String> {
    let addr = SocketAddr::new(host, port);
    let listener = TcpListener::bind(addr).map_err(|e| format!("Failed to bind to {addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to configure listener at {addr}: {e}"))?;
    Ok(listener)
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    host: IpAddr,
    port: u16,
    device: &str,
    half_precision: bool,
    gpt_model: Option<&std::path::Path>,
    sovits_model: Option<&std::path::Path>,
    bigvgan_model: Option<&std::path::Path>,
    bert_model: Option<&std::path::Path>,
    hubert_model: Option<&std::path::Path>,
    sv_model: Option<&std::path::Path>,
    max_cached_pipelines: usize,
    allow_external_reference_paths: bool,
    max_text_chars: usize,
    max_batch_items: usize,
    queue_timeout_secs: usize,
    preload_voices: &[String],
    models_dir: &std::path::Path,
    voices_dir: &std::path::Path,
    api_key: Option<&str>,
) -> Result<(), String> {
    crate::validate_bigvgan(bigvgan_model)?;
    let api_key = auth::ApiKey::parse(api_key)?;
    let auth_enabled = api_key.is_some();
    // Reserve the address before loading models so a bind failure is cheap.
    let listener = bind_listener(host, port)?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("Failed to read HTTP listener address: {e}"))?;
    let config = Config::builder()
        .with_device(device)
        .with_half_precision(half_precision)
        .build();
    let gpt_model = gpt_model.map(std::path::PathBuf::from);
    let sovits_model = sovits_model.map(std::path::PathBuf::from);
    let bert_model = bert_model.map(std::path::PathBuf::from);
    let hubert_model = hubert_model.map(std::path::PathBuf::from);
    let sv_model = sv_model.map(std::path::PathBuf::from);
    let shutdown = Shutdown::default();
    shutdown::run(shutdown.clone(), shutdown::GRACE_PERIOD, async {
        let loading_shutdown = shutdown.clone();
        let pipelines = tokio::task::spawn_blocking(move || {
            PipelineRegistry::load(
                config,
                gpt_model.as_deref(),
                sovits_model.as_deref(),
                None,
                bert_model.as_deref(),
                hubert_model.as_deref(),
                sv_model.as_deref(),
                max_cached_pipelines,
                loading_shutdown,
            )
        })
        .await
        .map_err(|error| format!("Model loading task failed: {error}"))??;
        if shutdown.is_stopping() {
            return Ok(());
        }
        let state = AppState {
            pipelines: pipelines.clone(),
            voices_dir: Arc::new(voices_dir.to_path_buf()),
            models_dir: Arc::new(models_dir.to_path_buf()),
            path_policy: request::RequestPathPolicy {
                allow_external_reference_paths,
            },
            max_text_chars,
            max_batch_items,
            queue_timeout: std::time::Duration::from_secs(queue_timeout_secs as u64),
            mcp_audio: mcp::McpAudioStore::default(),
        };
        for voice in preload_voices.iter().map(|voice| voice.trim()) {
            if shutdown.is_stopping() {
                pipelines.wait_for_idle().await;
                return Ok(());
            }
            if voice.is_empty() {
                continue;
            }
            info!(voice, "Preloading voice");
            if let Err(error) = warm_voice(&state, voice).await {
                if shutdown.is_stopping() {
                    pipelines.wait_for_idle().await;
                    return Ok(());
                }
                return Err(format!("Failed to preload voice '{voice}': {error}"));
            }
        }
        let app = build_router(state, api_key);

        let listener = tokio::net::TcpListener::from_std(listener)
            .map_err(|e| format!("Failed to register listener at {addr}: {e}"))?;
        info!("Starting HTTP server on {addr}");
        print_server_ready(addr, max_cached_pipelines, auth_enabled);
        serve(listener, app, pipelines).await
    })
}

async fn serve(
    listener: tokio::net::TcpListener,
    app: Router,
    pipelines: PipelineRegistry,
) -> Result<(), String> {
    let shutdown = pipelines.shutdown.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move { shutdown.cancelled().await })
        .await
        .map_err(|error| format!("Server error: {error}"))?;
    pipelines.wait_for_idle().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn check_health_on(host: IpAddr) {
        let listener = bind_listener(host, 0).unwrap();
        let addr = listener.local_addr().unwrap();
        assert_eq!(addr.ip(), host);
        assert_ne!(addr.port(), 0);
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let task = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/health", get(health_handler))
                    .with_state(Shutdown::default()),
            )
            .await
            .unwrap();
        });
        let result = tokio::time::timeout(Duration::from_secs(5), async {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).await.unwrap();
            response
        })
        .await;
        task.abort();
        let response = result.expect("health request should complete");
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        assert!(response.ends_with("OK"), "{response}");
    }

    #[tokio::test]
    async fn health_is_reachable_on_ipv4_loopback() {
        check_health_on(Ipv4Addr::LOCALHOST.into()).await;
    }

    #[tokio::test]
    async fn health_is_reachable_on_ipv6_loopback() {
        check_health_on(Ipv6Addr::LOCALHOST.into()).await;
    }

    #[tokio::test]
    async fn workbench_is_reachable_on_root_and_index() {
        let listener = bind_listener(Ipv4Addr::LOCALHOST.into(), 0).unwrap();
        let addr = listener.local_addr().unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let task = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/", get(ui::workbench_handler))
                    .route("/index.html", get(ui::workbench_handler)),
            )
            .await
            .unwrap();
        });
        for path in ["/", "/index.html"] {
            let result = tokio::time::timeout(Duration::from_secs(5), async {
                let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
                stream
                    .write_all(
                        format!(
                            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                let mut response = String::new();
                stream.read_to_string(&mut response).await.unwrap();
                response
            })
            .await;
            let response = result.expect("workbench request should complete");
            assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
            assert!(
                response.contains("content-type: text/html; charset=utf-8\r\n"),
                "{response}"
            );
            assert!(response.contains("content-security-policy:"), "{response}");
            assert!(response.contains("<!DOCTYPE html>"), "{response}");
        }
        task.abort();
    }

    #[test]
    fn occupied_port_fails_before_loading_models() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let missing = std::path::Path::new("missing-model.safetensors");
        let error = run(
            addr.ip(),
            addr.port(),
            "cpu",
            false,
            Some(missing),
            Some(missing),
            None,
            None,
            None,
            None,
            1,
            false,
            100,
            1,
            1,
            &[],
            missing,
            missing,
            None,
        )
        .unwrap_err();
        assert!(
            error.starts_with(&format!("Failed to bind to {addr}:")),
            "{error}"
        );
    }

    #[test]
    fn invalid_api_key_fails_before_loading_models() {
        let missing = std::path::Path::new("missing-model.safetensors");
        let error = run(
            Ipv4Addr::LOCALHOST.into(),
            0,
            "cpu",
            false,
            Some(missing),
            Some(missing),
            None,
            None,
            None,
            None,
            1,
            false,
            100,
            1,
            1,
            &[],
            missing,
            missing,
            Some(" bad-key "),
        )
        .unwrap_err();
        assert!(error.contains(auth::API_KEY_ENV), "{error}");
        assert!(!error.contains("bad-key"), "{error}");
    }

    async fn send_raw_http(addr: SocketAddr, request: &str) -> String {
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(request.as_bytes()).await.unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).await.unwrap();
            response
        })
        .await
        .expect("HTTP request should complete")
    }

    #[tokio::test]
    async fn protected_routes_require_bearer_auth_while_health_and_workbench_stay_public() {
        let listener = bind_listener(Ipv4Addr::LOCALHOST.into(), 0).unwrap();
        let addr = listener.local_addr().unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let api_key = auth::ApiKey::parse(Some("test-secret-key")).unwrap();
        let app = build_router(AppState::for_test(), api_key);
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let health = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(health.starts_with("HTTP/1.1 200 OK\r\n"), "{health}");
        assert!(health.ends_with("OK"), "{health}");

        for path in ["/", "/index.html"] {
            let page = send_raw_http(
                addr,
                &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
            )
            .await;
            assert!(page.starts_with("HTTP/1.1 200 OK\r\n"), "{page}");
            assert!(page.contains("<!DOCTYPE html>"), "{page}");
        }

        let protected_requests = [
            ("GET", "/status", ""),
            ("GET", "/voices", ""),
            ("POST", "/warmup", "not-json"),
            ("POST", "/tts", "not-json"),
            ("POST", "/tts/stream", "not-json"),
            ("POST", "/tts/batch", "not-json"),
            ("POST", "/v1/audio/speech", "not-json"),
            ("POST", "/mcp", "not-json"),
            ("GET", "/mcp/audio/missing.wav", ""),
        ];
        for (method, path, body) in protected_requests {
            for auth_header in ["", "Authorization: Bearer wrong-key\r\n"] {
                let req = format!(
                    "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth_header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let resp = send_raw_http(addr, &req).await;
                assert!(
                    resp.starts_with("HTTP/1.1 401 Unauthorized\r\n"),
                    "{method} {path} ({auth_header:?}) -> {resp}"
                );
                assert!(
                    resp.contains("www-authenticate: Bearer\r\n"),
                    "{method} {path} -> {resp}"
                );
                assert!(resp.contains("Unauthorized"), "{method} {path} -> {resp}");
            }
        }

        for path in ["/status", "/voices"] {
            let resp = send_raw_http(
                addr,
                &format!(
                    "GET {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret-key\r\nConnection: close\r\n\r\n"
                ),
            )
            .await;
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{path} -> {resp}");
        }

        // Valid key passes auth middleware and reaches handler body validation (not 401).
        let tts_authed = send_raw_http(
            addr,
            "POST /tts HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret-key\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        )
        .await;
        assert!(
            !tts_authed.starts_with("HTTP/1.1 401 "),
            "authorized request should not be rejected with 401: {tts_authed}"
        );

        task.abort();
    }

    #[tokio::test]
    async fn unprotected_router_allows_business_routes_without_auth() {
        let listener = bind_listener(Ipv4Addr::LOCALHOST.into(), 0).unwrap();
        let addr = listener.local_addr().unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let app = build_router(AppState::for_test(), None);
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        for path in ["/health", "/", "/status", "/voices"] {
            let resp = send_raw_http(
                addr,
                &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
            )
            .await;
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{path} -> {resp}");
        }

        task.abort();
    }

    #[tokio::test]
    async fn tcp_client_disconnect_cancels_buffered_and_streaming_workers() {
        use axum::body::Body;
        use axum::extract::State;
        use axum::http::StatusCode;
        use axum::response::Response;
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Clone)]
        struct Probe {
            state: AppState,
            started: Arc<tokio::sync::Notify>,
            cancelled: Arc<AtomicBool>,
        }

        async fn buffered_probe(State(probe): State<Probe>) -> Result<Response<Body>, StatusCode> {
            let lease = probe
                .state
                .pipelines
                .acquire_pipeline(&Default::default(), probe.state.queue_timeout)
                .await
                .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
            let started = Arc::clone(&probe.started);
            let cancelled = Arc::clone(&probe.cancelled);
            lease
                .run_cancellable(move |_, cancel| {
                    started.notify_one();
                    let deadline = std::time::Instant::now() + Duration::from_secs(5);
                    while !cancel.is_cancelled() {
                        if std::time::Instant::now() >= deadline {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    cancelled.store(true, Ordering::SeqCst);
                })
                .await
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            Ok(Response::new(Body::from("done")))
        }

        async fn stream_probe(State(probe): State<Probe>) -> Result<Response<Body>, StatusCode> {
            let lease = probe
                .state
                .pipelines
                .acquire_pipeline(&Default::default(), probe.state.queue_timeout)
                .await
                .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
            let started = Arc::clone(&probe.started);
            let cancelled = Arc::clone(&probe.cancelled);
            let stream = lease.spawn_stream_cancellable(2, move |_, tx, cancel| {
                let _ = tx.blocking_send(Ok(b"chunk-1\n".to_vec()));
                started.notify_one();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !cancel.is_cancelled() {
                    if std::time::Instant::now() >= deadline {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                cancelled.store(true, Ordering::SeqCst);
            });
            Ok(Response::builder()
                .status(StatusCode::OK)
                .body(Body::from_stream(stream))
                .unwrap())
        }

        async fn stream_before_first_chunk_probe(
            State(probe): State<Probe>,
        ) -> Result<Response<Body>, StatusCode> {
            let lease = probe
                .state
                .pipelines
                .acquire_pipeline(&Default::default(), probe.state.queue_timeout)
                .await
                .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
            let started = Arc::clone(&probe.started);
            let cancelled = Arc::clone(&probe.cancelled);
            let stream = lease.spawn_stream_cancellable(2, move |_, _tx, cancel| {
                started.notify_one();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !cancel.is_cancelled() {
                    if std::time::Instant::now() >= deadline {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                cancelled.store(true, Ordering::SeqCst);
            });
            Ok(Response::builder()
                .status(StatusCode::OK)
                .body(Body::from_stream(stream))
                .unwrap())
        }

        for path in ["/buffered", "/stream", "/stream-before-first-chunk"] {
            let state = AppState::for_test();
            let probe = Probe {
                state: state.clone(),
                started: Arc::new(tokio::sync::Notify::new()),
                cancelled: Arc::new(AtomicBool::new(false)),
            };
            let app = Router::new()
                .route("/buffered", post(buffered_probe))
                .route("/stream", post(stream_probe))
                .route(
                    "/stream-before-first-chunk",
                    post(stream_before_first_chunk_probe),
                )
                .with_state(probe.clone());
            let listener = bind_listener(Ipv4Addr::LOCALHOST.into(), 0).unwrap();
            let addr = listener.local_addr().unwrap();
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });

            let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await.unwrap();
            tokio::time::timeout(Duration::from_secs(2), probe.started.notified())
                .await
                .unwrap();

            // Simulate barge-in / client disconnect by dropping the TCP socket mid-inference.
            drop(client);

            tokio::time::timeout(Duration::from_secs(2), state.pipelines.wait_for_idle())
                .await
                .unwrap();
            assert!(
                probe.cancelled.load(Ordering::SeqCst),
                "{path}: TCP disconnect did not trigger cooperative cancellation"
            );
            assert!(!state.pipelines.status().await.busy);

            server.abort();
        }
    }
}
