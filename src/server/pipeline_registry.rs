//! Bounded model-pipeline cache and global inference serialization.

use super::shutdown::Shutdown;
use gpt_sovits_rs::voice::VoiceModelPaths;
use gpt_sovits_rs::{CancelToken, Config, Pipeline, SharedPipelineResources};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::{Mutex, OwnedMutexGuard, mpsc};
use tokio_stream::{Stream, wrappers::ReceiverStream};
use tracing::{error, info};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    gpt: Option<PathBuf>,
    sovits: Option<PathBuf>,
}

struct PipelineCache {
    entries: HashMap<PipelineKey, Arc<Mutex<Pipeline>>>,
    lru: VecDeque<PipelineKey>,
    capacity: usize,
}

impl PipelineCache {
    fn new(capacity: usize, key: PipelineKey, pipeline: Pipeline) -> Self {
        let mut entries = HashMap::new();
        entries.insert(key.clone(), Arc::new(Mutex::new(pipeline)));
        Self {
            entries,
            lru: VecDeque::from([key]),
            capacity: capacity.max(1),
        }
    }

    fn get(&mut self, key: &PipelineKey) -> Option<Arc<Mutex<Pipeline>>> {
        let pipeline = self.entries.get(key).cloned()?;
        self.touch(key);
        Some(pipeline)
    }

    fn evict_before_insert(
        &mut self,
        key: &PipelineKey,
    ) -> Option<(PipelineKey, Arc<Mutex<Pipeline>>)> {
        if self.entries.contains_key(key) || self.entries.len() < self.capacity {
            return None;
        }
        while let Some(oldest) = self.lru.pop_front() {
            if let Some(pipeline) = self.entries.remove(&oldest) {
                return Some((oldest, pipeline));
            }
        }
        None
    }

    fn insert(&mut self, key: PipelineKey, pipeline: Arc<Mutex<Pipeline>>) {
        self.entries.insert(key.clone(), pipeline);
        self.touch(&key);
    }

    fn touch(&mut self, key: &PipelineKey) {
        self.lru.retain(|candidate| candidate != key);
        self.lru.push_back(key.clone());
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

#[derive(Clone)]
pub(super) struct PipelineRegistry {
    pub(super) shutdown: Shutdown,
    config: Arc<Config>,
    defaults: Arc<PipelineKey>,
    shared_resources: Arc<SharedPipelineResources>,
    cache: Arc<std::sync::Mutex<PipelineCache>>,
    operation: Arc<Mutex<()>>,
    metrics: Arc<PipelineMetrics>,
}

struct CancelOnDrop {
    token: CancelToken,
    armed: bool,
}

impl CancelOnDrop {
    fn new(token: CancelToken) -> Self {
        Self { token, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
        }
    }
}

/// Response body stream that signals cooperative cancellation when dropped before EOF.
pub(super) struct CancellableStream {
    inner: ReceiverStream<Result<Vec<u8>, String>>,
    cancel: CancelToken,
    finished: bool,
}

impl Stream for CancellableStream {
    type Item = Result<Vec<u8>, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            self.finished = true;
        }
        poll.map(|opt| opt.map(|item| item.map_err(std::io::Error::other)))
    }
}

impl Drop for CancellableStream {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
    }
}

pub(super) struct PipelineLease {
    pipeline: Arc<Mutex<Pipeline>>,
    _operation: OwnedMutexGuard<()>,
}

impl PipelineLease {
    pub(super) fn spawn<R: Send + 'static>(
        self,
        work: impl FnOnce(&mut Pipeline) -> R + Send + 'static,
    ) -> tokio::task::JoinHandle<R> {
        tokio::task::spawn_blocking(move || {
            // Capture the entire lease so cancellation cannot release the slot early.
            let lease = self;
            let mut pipeline = lease.pipeline.blocking_lock();
            // Busy blocking threads never exit, so Metal encoders would otherwise pile up in
            // the thread's implicit autorelease pool for as long as requests keep arriving.
            #[cfg(all(target_os = "macos", feature = "metal"))]
            return objc2::rc::autoreleasepool(|_| work(&mut pipeline));
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            work(&mut pipeline)
        })
    }

    /// Runs blocking synthesis on the leased pipeline and signals `CancelToken`
    /// if the awaiting HTTP request future is dropped before completion.
    pub(super) async fn run_cancellable<R: Send + 'static>(
        self,
        work: impl FnOnce(&mut Pipeline, &CancelToken) -> R + Send + 'static,
    ) -> Result<R, tokio::task::JoinError> {
        let cancel = CancelToken::new();
        let mut guard = CancelOnDrop::new(cancel.clone());
        let result = self.spawn(move |pipeline| work(pipeline, &cancel)).await;
        guard.disarm();
        result
    }

    pub(super) fn spawn_stream(
        self,
        capacity: usize,
        work: impl FnOnce(&mut Pipeline, mpsc::Sender<Result<Vec<u8>, String>>) + Send + 'static,
    ) -> mpsc::Receiver<Result<Vec<u8>, String>> {
        let (tx, rx) = mpsc::channel(capacity);
        let worker_tx = tx.clone();
        let task = self.spawn(move |pipeline| work(pipeline, worker_tx));
        tokio::spawn(async move {
            if let Err(failure) = task.await {
                error!(
                    panic = failure.is_panic(),
                    "Streaming inference task failed"
                );
                let _ = tx
                    .send(Err("streaming inference task failed".to_string()))
                    .await;
            }
        });
        rx
    }

    /// Runs streaming synthesis and signals `CancelToken` immediately if the
    /// client drops the response body before the stream reaches EOF.
    pub(super) fn spawn_stream_cancellable(
        self,
        capacity: usize,
        work: impl FnOnce(&mut Pipeline, mpsc::Sender<Result<Vec<u8>, String>>, CancelToken)
        + Send
        + 'static,
    ) -> CancellableStream {
        let cancel = CancelToken::new();
        let worker_cancel = cancel.clone();
        let rx = self.spawn_stream(capacity, move |pipeline, tx| {
            work(pipeline, tx, worker_cancel)
        });
        CancellableStream {
            inner: ReceiverStream::new(rx),
            cancel,
            finished: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PipelineStatus {
    pub(super) stopping: bool,
    pub(super) cached: usize,
    pub(super) capacity: usize,
    pub(super) cache_hits: u64,
    pub(super) cache_misses: u64,
    pub(super) evictions: u64,
    pub(super) queued_requests: usize,
    pub(super) busy: bool,
}

#[derive(Default)]
struct PipelineMetrics {
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    evictions: AtomicU64,
    queued_requests: AtomicUsize,
}

struct QueueGuard(Arc<PipelineMetrics>);

impl QueueGuard {
    fn new(metrics: Arc<PipelineMetrics>) -> Self {
        metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
        Self(metrics)
    }
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.0.queued_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

impl PipelineRegistry {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        config: Config,
        gpt_model: Option<&Path>,
        sovits_model: Option<&Path>,
        bigvgan_model: Option<&Path>,
        bert_model: Option<&Path>,
        hubert_model: Option<&Path>,
        sv_model: Option<&Path>,
        cache_capacity: usize,
        shutdown: Shutdown,
    ) -> Result<Self, String> {
        crate::validate_bigvgan(bigvgan_model)?;
        let defaults = PipelineKey {
            gpt: gpt_model.map(PathBuf::from),
            sovits: sovits_model.map(PathBuf::from),
        }
        .normalized();
        let mut default_pipeline = load_pipeline(config.clone(), &defaults, None)?;
        if let Some(path) = bert_model {
            info!("Loading shared BERT model from {:?}", path);
            default_pipeline
                .load_bert(path)
                .map_err(|e| format!("Failed to load BERT model: {e}"))?;
        }
        if let Some(path) = hubert_model {
            info!("Loading shared HuBERT model from {:?}", path);
            default_pipeline
                .load_hubert(path)
                .map_err(|e| format!("Failed to load HuBERT model: {e}"))?;
        }
        if let Some(path) = sv_model {
            info!("Loading shared SV model from {:?}", path);
            default_pipeline
                .load_sv(path)
                .map_err(|e| format!("Failed to load SV model: {e}"))?;
        }
        Ok(Self::new(
            config,
            defaults,
            default_pipeline,
            cache_capacity,
            shutdown,
        ))
    }

    fn new(
        config: Config,
        defaults: PipelineKey,
        default_pipeline: Pipeline,
        cache_capacity: usize,
        shutdown: Shutdown,
    ) -> Self {
        let shared_resources = default_pipeline.shared_resources();
        Self {
            shutdown,
            config: Arc::new(config),
            defaults: Arc::new(defaults.clone()),
            shared_resources: Arc::new(shared_resources),
            cache: Arc::new(std::sync::Mutex::new(PipelineCache::new(
                cache_capacity,
                defaults,
                default_pipeline,
            ))),
            operation: Arc::new(Mutex::new(())),
            metrics: Arc::new(PipelineMetrics::default()),
        }
    }

    pub(super) fn sovits_path(&self, models: &VoiceModelPaths) -> Option<PathBuf> {
        self.key_for(models).sovits
    }

    fn key_for(&self, models: &VoiceModelPaths) -> PipelineKey {
        PipelineKey {
            gpt: models.gpt.clone().or_else(|| self.defaults.gpt.clone()),
            sovits: models
                .sovits
                .clone()
                .or_else(|| self.defaults.sovits.clone()),
        }
        .normalized()
    }

    pub(super) async fn acquire_pipeline(
        &self,
        models: &VoiceModelPaths,
        queue_timeout: Duration,
    ) -> Result<PipelineLease, String> {
        crate::validate_bigvgan(models.bigvgan.as_deref())?;
        if self.shutdown.is_stopping() {
            return Err("Service is stopping".to_string());
        }
        // Cover cold loading and inference with one lease so waiting requests cannot
        // retain extra pipelines or start duplicate loads.
        let queued = QueueGuard::new(Arc::clone(&self.metrics));
        let operation = tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => return Err("Service is stopping".to_string()),
            result = tokio::time::timeout(queue_timeout, Arc::clone(&self.operation).lock_owned()) => {
                result.map_err(|_| {
                    format!(
                        "Inference queue timed out after {} second(s)",
                        queue_timeout.as_secs()
                    )
                })?
            }
        };
        drop(queued);
        if self.shutdown.is_stopping() {
            return Err("Service is stopping".to_string());
        }
        let key = self.key_for(models);
        if let Some(pipeline) = self
            .cache
            .lock()
            .expect("pipeline cache lock poisoned")
            .get(&key)
        {
            self.metrics.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(PipelineLease {
                pipeline,
                _operation: operation,
            });
        }
        self.metrics.cache_misses.fetch_add(1, Ordering::Relaxed);

        let evicted = self
            .cache
            .lock()
            .expect("pipeline cache lock poisoned")
            .evict_before_insert(&key);
        if let Some((evicted_key, pipeline)) = evicted {
            self.metrics.evictions.fetch_add(1, Ordering::Relaxed);
            info!(?evicted_key, "Evicting least recently used model pipeline");
            drop(pipeline);
        }

        let config = (*self.config).clone();
        let shared_resources = Arc::clone(&self.shared_resources);
        let cache = Arc::clone(&self.cache);
        let (loaded, operation) = tokio::task::spawn_blocking(move || {
            // Cold loading must keep the slot and populate the cache even if its async caller disconnects.
            let loaded = load_pipeline(config, &key, Some(&shared_resources)).map(|pipeline| {
                let loaded = Arc::new(Mutex::new(pipeline));
                cache
                    .lock()
                    .expect("pipeline cache lock poisoned")
                    .insert(key, Arc::clone(&loaded));
                loaded
            });
            (loaded, operation)
        })
        .await
        .map_err(|e| format!("Pipeline loader task failed: {e}"))?;

        Ok(PipelineLease {
            pipeline: loaded?,
            _operation: operation,
        })
    }

    pub(super) async fn status(&self) -> PipelineStatus {
        let (cached, capacity) = {
            let cache = self.cache.lock().expect("pipeline cache lock poisoned");
            (cache.len(), cache.capacity)
        };
        PipelineStatus {
            stopping: self.shutdown.is_stopping(),
            cached,
            capacity,
            cache_hits: self.metrics.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.metrics.cache_misses.load(Ordering::Relaxed),
            evictions: self.metrics.evictions.load(Ordering::Relaxed),
            queued_requests: self.metrics.queued_requests.load(Ordering::Relaxed),
            busy: self.operation.try_lock().is_err(),
        }
    }

    pub(super) async fn wait_for_idle(&self) {
        let _operation = self.operation.lock().await;
    }

    #[cfg(test)]
    pub(super) fn for_test() -> Self {
        let config = Config::builder().with_device("cpu").build();
        let pipeline = Pipeline::new(config.clone()).unwrap();
        Self::new(
            config,
            PipelineKey {
                gpt: None,
                sovits: None,
            },
            pipeline,
            1,
            Shutdown::default(),
        )
    }
}

impl PipelineKey {
    fn normalized(mut self) -> Self {
        self.gpt = normalize_model_path(self.gpt);
        self.sovits = normalize_model_path(self.sovits);
        self
    }
}

fn normalize_model_path(path: Option<PathBuf>) -> Option<PathBuf> {
    path.map(|path| path.canonicalize().unwrap_or(path))
}

fn load_pipeline(
    config: Config,
    key: &PipelineKey,
    shared_resources: Option<&SharedPipelineResources>,
) -> Result<Pipeline, String> {
    let mut pipeline = match shared_resources {
        Some(resources) => Pipeline::new_with_shared_resources(config, resources),
        None => Pipeline::new(config),
    }
    .map_err(|e| format!("Failed to initialize pipeline: {e}"))?;

    if let Some(path) = key.gpt.as_deref() {
        info!("Loading GPT model from {:?}", path);
        pipeline
            .load_gpt(path)
            .map_err(|e| format!("Failed to load GPT model: {e}"))?;
    }
    if let Some(path) = key.sovits.as_deref() {
        info!("Loading SoVITS model from {:?}", path);
        pipeline
            .load_sovits(path)
            .map_err(|e| format!("Failed to load SoVITS model: {e}"))?;
    }
    Ok(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_feature_models_must_load_successfully() {
        let corrupt = tempfile::NamedTempFile::new().unwrap();
        for (bert, hubert, sv, name) in [
            (Some(corrupt.path()), None, None, "BERT"),
            (None, Some(corrupt.path()), None, "HuBERT"),
            (None, None, Some(corrupt.path()), "SV"),
        ] {
            let result = PipelineRegistry::load(
                Config::builder().with_device("cpu").build(),
                None,
                None,
                None,
                bert,
                hubert,
                sv,
                1,
                Shutdown::default(),
            );
            let error = result
                .err()
                .expect("configured corrupt model must prevent startup");
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn unconfigured_feature_models_remain_optional() {
        assert!(
            PipelineRegistry::load(
                Config::builder().with_device("cpu").build(),
                None,
                None,
                None,
                None,
                None,
                None,
                1,
                Shutdown::default(),
            )
            .is_ok()
        );
    }

    fn empty_pipeline() -> Pipeline {
        Pipeline::new(Config::builder().with_device("cpu").build()).unwrap()
    }

    fn key(name: &str) -> PipelineKey {
        PipelineKey {
            gpt: Some(PathBuf::from(format!("{name}-gpt.safetensors"))),
            sovits: Some(PathBuf::from(format!("{name}-sovits.safetensors"))),
        }
    }

    fn empty_registry() -> PipelineRegistry {
        PipelineRegistry::for_test()
    }

    #[tokio::test]
    async fn blocking_workers_keep_the_lease_after_the_request_is_cancelled() {
        for cancel in [false, true] {
            let registry = empty_registry();
            let lease = registry
                .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
                .await
                .unwrap();
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let (finish_tx, finish_rx) = std::sync::mpsc::channel();
            let request = tokio::spawn(async move {
                lease
                    .spawn(move |_| {
                        started_tx.send(()).unwrap();
                        finish_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    })
                    .await
                    .unwrap();
            });
            started_rx.await.unwrap();
            if cancel {
                request.abort();
            }
            let busy = registry.status().await.busy;
            let waiting = registry
                .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_millis(10))
                .await;
            finish_tx.send(()).unwrap();
            let result = request.await;
            if cancel {
                assert!(result.unwrap_err().is_cancelled());
            } else {
                result.unwrap();
            }
            assert!(busy, "cancel={cancel}: worker lost its lease");
            assert!(waiting.is_err(), "cancel={cancel}: another request entered");
            assert_eq!(registry.status().await.queued_requests, 0);
            registry
                .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
                .await
                .unwrap();
            assert!(!registry.status().await.busy);
        }
    }

    #[tokio::test]
    async fn a_panicking_worker_releases_the_pipeline_and_operation_locks() {
        let registry = empty_registry();
        let lease = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let error = lease
            .spawn(|_| panic!("worker failure probe"))
            .await
            .unwrap_err();
        assert!(error.is_panic());
        let recovered = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        recovered
            .spawn(|pipeline| assert!(!pipeline.is_ready()))
            .await
            .unwrap();
        assert!(!registry.status().await.busy);
    }

    #[tokio::test]
    async fn streaming_panics_are_errors_before_eof() {
        for after_chunk in [false, true] {
            let registry = empty_registry();
            let lease = registry
                .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
                .await
                .unwrap();
            let mut receiver = lease.spawn_stream(1, move |_, tx| {
                if after_chunk {
                    tx.blocking_send(Ok(vec![1, 2, 3])).unwrap();
                }
                panic!("private panic payload");
            });
            tokio::time::timeout(Duration::from_secs(2), async {
                if after_chunk {
                    assert_eq!(receiver.recv().await.unwrap().unwrap(), [1, 2, 3]);
                }
                assert_eq!(
                    receiver.recv().await.unwrap().unwrap_err(),
                    "streaming inference task failed"
                );
                assert!(receiver.recv().await.is_none());
            })
            .await
            .unwrap();
            registry.wait_for_idle().await;
            assert!(!registry.status().await.busy);
        }
    }

    #[tokio::test]
    async fn successful_streams_end_without_an_error() {
        let registry = empty_registry();
        let lease = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let mut receiver = lease.spawn_stream(1, |_, tx| {
            tx.blocking_send(Ok(vec![1])).unwrap();
            tx.blocking_send(Ok(vec![2])).unwrap();
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            assert_eq!(receiver.recv().await.unwrap().unwrap(), [1]);
            assert_eq!(receiver.recv().await.unwrap().unwrap(), [2]);
            assert!(receiver.recv().await.is_none());
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn shutdown_rejects_new_and_queued_work_without_loading_models() {
        let registry = empty_registry();
        let active = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let waiting_registry = registry.clone();
        let waiting = tokio::spawn(async move {
            waiting_registry
                .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(60))
                .await
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while registry.status().await.queued_requests != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        registry.shutdown.begin(Duration::from_secs(1));
        let error = tokio::time::timeout(Duration::from_secs(2), waiting)
            .await
            .unwrap()
            .unwrap()
            .err()
            .unwrap();
        assert_eq!(error, "Service is stopping");
        let missing = VoiceModelPaths {
            gpt: Some(PathBuf::from("missing-gpt.safetensors")),
            ..Default::default()
        };
        assert_eq!(
            registry
                .acquire_pipeline(&missing, Duration::from_secs(1))
                .await
                .err()
                .unwrap(),
            "Service is stopping"
        );
        let status = registry.status().await;
        assert!(status.stopping && status.busy);
        assert_eq!(status.queued_requests, 0);
        assert_eq!(status.cache_misses, 0);
        drop(active);
        registry.wait_for_idle().await;
    }

    #[test]
    fn cache_evicts_the_least_recently_used_entry() {
        let first = key("first");
        let second = key("second");
        let third = key("third");
        let mut cache = PipelineCache::new(2, first.clone(), empty_pipeline());
        cache.insert(second.clone(), Arc::new(Mutex::new(empty_pipeline())));
        assert!(cache.get(&first).is_some());

        let (evicted, pipeline) = cache
            .evict_before_insert(&third)
            .expect("full cache should evict one entry");
        drop(pipeline);
        cache.insert(third.clone(), Arc::new(Mutex::new(empty_pipeline())));

        assert_eq!(evicted, second);
        assert!(cache.entries.contains_key(&first));
        assert!(cache.entries.contains_key(&third));
        assert_eq!(cache.entries.len(), 2);
    }

    #[tokio::test]
    async fn leases_serialize_requests_globally() {
        let config = Config::builder().with_device("cpu").build();
        let registry = PipelineRegistry::new(
            config,
            PipelineKey {
                gpt: None,
                sovits: None,
            },
            empty_pipeline(),
            2,
            Shutdown::default(),
        );
        let first = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let active_status = registry.status().await;
        assert!(active_status.busy);
        assert_eq!(active_status.cache_hits, 1);
        let waiting_registry = registry.clone();
        let waiting = tokio::spawn(async move {
            let lease = waiting_registry
                .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
                .await
                .unwrap();
            drop(lease);
        });

        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        assert_eq!(registry.status().await.queued_requests, 1);
        drop(first);
        waiting.await.unwrap();
        let complete_status = registry.status().await;
        assert!(!complete_status.busy);
        assert_eq!(complete_status.cache_hits, 2);
        assert_eq!(complete_status.queued_requests, 0);
    }

    #[tokio::test]
    async fn queue_timeout_does_not_leave_a_waiter_count() {
        let registry = PipelineRegistry::new(
            Config::builder().with_device("cpu").build(),
            PipelineKey {
                gpt: None,
                sovits: None,
            },
            empty_pipeline(),
            1,
            Shutdown::default(),
        );
        let active = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let error = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_millis(1))
            .await
            .err()
            .expect("second request should time out");

        assert!(error.contains("Inference queue timed out"));
        assert_eq!(registry.status().await.queued_requests, 0);
        drop(active);
    }

    #[tokio::test]
    async fn run_cancellable_signals_worker_and_releases_slot_when_future_is_dropped() {
        let registry = empty_registry();
        let lease = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (cancelled_tx, cancelled_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let request = tokio::spawn(async move {
            let _ = lease
                .run_cancellable(move |_, cancel| {
                    started_tx.send(()).unwrap();
                    let deadline = std::time::Instant::now() + Duration::from_secs(5);
                    while !cancel.is_cancelled() {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "worker did not observe cancellation"
                        );
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    cancelled_tx.send(()).unwrap();
                    // Hold lease briefly after observing cancel to prove slot stays locked until unwind.
                    release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                })
                .await;
        });

        started_rx.await.unwrap();
        request.abort();
        let _ = request.await;

        // Worker sees cancel immediately, yet still owns the slot until it unwinds.
        tokio::time::timeout(Duration::from_secs(2), cancelled_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(registry.status().await.busy);

        // Once the worker exits after cancellation, the slot is immediately free.
        release_tx.send(()).unwrap();
        registry.wait_for_idle().await;
        assert!(!registry.status().await.busy);
    }

    #[tokio::test]
    async fn spawn_stream_cancellable_signals_worker_on_early_drop_and_not_on_eof() {
        use tokio_stream::StreamExt;

        // 1. Clean EOF does NOT trigger cancellation.
        let registry = empty_registry();
        let lease = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let observed_cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed_worker = Arc::clone(&observed_cancel);
        let mut stream = lease.spawn_stream_cancellable(2, move |_, tx, cancel| {
            tx.blocking_send(Ok(b"chunk".to_vec())).unwrap();
            observed_worker.store(cancel.is_cancelled(), Ordering::SeqCst);
        });
        assert_eq!(stream.next().await.unwrap().unwrap(), b"chunk");
        assert!(stream.next().await.is_none());
        drop(stream);
        registry.wait_for_idle().await;
        assert!(!observed_cancel.load(Ordering::SeqCst));

        // 2. Dropping stream before EOF immediately triggers cancellation and frees slot.
        let lease = registry
            .acquire_pipeline(&VoiceModelPaths::default(), Duration::from_secs(1))
            .await
            .unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (cancelled_tx, cancelled_rx) = tokio::sync::oneshot::channel();
        let stream = lease.spawn_stream_cancellable(2, move |_, _tx, cancel| {
            started_tx.send(()).unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !cancel.is_cancelled() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "streaming worker did not observe cancellation"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
            cancelled_tx.send(()).unwrap();
        });
        started_rx.await.unwrap();
        drop(stream);
        tokio::time::timeout(Duration::from_secs(2), cancelled_rx)
            .await
            .unwrap()
            .unwrap();
        registry.wait_for_idle().await;
        assert!(!registry.status().await.busy);
    }

    #[tokio::test]
    async fn cold_load_replaces_evicted_entry_and_hits_cache_on_reuse() {
        use candle_core::{DType, Device, Tensor};

        let weights: HashMap<_, _> = [
            "model.ar_text_embedding.word_embeddings.weight",
            "model.ar_audio_embedding.word_embeddings.weight",
            "model.h.layers.0.linear1.weight",
            "model.ar_predict_layer.weight",
        ]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                Tensor::zeros((16, 16), DType::F32, &Device::Cpu).unwrap(),
            )
        })
        .collect();
        let gpt_file = tempfile::NamedTempFile::new().unwrap();
        candle_core::safetensors::save(&weights, gpt_file.path()).unwrap();

        let registry = empty_registry();
        let custom = VoiceModelPaths {
            gpt: Some(gpt_file.path().to_path_buf()),
            ..Default::default()
        };
        let lease = registry
            .acquire_pipeline(&custom, Duration::from_secs(2))
            .await
            .unwrap();
        lease
            .spawn(|pipeline| assert!(pipeline.gpt_model().is_some()))
            .await
            .unwrap();
        let status = registry.status().await;
        assert_eq!(status.cached, 1);
        assert_eq!(status.cache_misses, 1);
        assert_eq!(status.evictions, 1);

        let reused = registry
            .acquire_pipeline(&custom, Duration::from_secs(2))
            .await
            .unwrap();
        drop(reused);
        let status = registry.status().await;
        assert_eq!(status.cached, 1);
        assert_eq!(status.cache_hits, 1);
        assert_eq!(status.cache_misses, 1);
    }
}
