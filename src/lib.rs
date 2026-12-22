//! GPT-SoVITS Rust Implementation
//!
//! A high-performance text-to-speech inference engine implemented in Rust.
//!
//! # Example
//!
//! ```rust,no_run
//! use gpt_sovits_rs::{Pipeline, Config, InferenceOptions};
//!
//! let config = Config::default();
//! let mut pipeline = Pipeline::new(config).unwrap();
//!
//! pipeline.load_gpt("models/gpt-model.safetensors").unwrap();
//! pipeline.load_sovits("models/sovits-model.safetensors").unwrap();
//!
//! let options = InferenceOptions::default();
//! let audio = pipeline.inference(
//!     "你好，这是测试文本",
//!     "ref.wav",
//!     "参考文本",
//!     &options
//! ).unwrap();
//!
//! audio.save("output.wav").unwrap();
//! ```

pub mod audio_checks;
pub mod config;
#[cfg(not(target_arch = "wasm32"))]
pub mod inference;
#[cfg(feature = "mkl")]
mod mkl_compat;
pub mod model_paths;
pub mod models;
pub mod text_frontend;
pub mod utils;
#[cfg(not(target_arch = "wasm32"))]
pub mod voice;

// Re-export main types
pub use config::Config;
#[cfg(not(target_arch = "wasm32"))]
pub use inference::{
    InferenceOptions, Pipeline, SharedPipelineResources, SplitMethod, split_cut5_for_language,
    split_sentences, split_sentences_for_language,
};
pub use utils::AudioBuffer;

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Language identifiers. Synthesis supports Chinese, English, and automatic selection between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Language {
    #[default]
    Chinese,
    English,
    Japanese,
    Korean,
    Cantonese,
    Auto,
}

impl Language {
    pub fn code(self) -> &'static str {
        match self {
            Self::Chinese => "zh",
            Self::English => "en",
            Self::Japanese => "ja",
            Self::Korean => "ko",
            Self::Cantonese => "yue",
            Self::Auto => "auto",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "zh" | "zh-cn" | "chinese" | "中文" => Some(Language::Chinese),
            "en" | "english" | "英文" => Some(Language::English),
            "ja" | "japanese" | "日文" => Some(Language::Japanese),
            "ko" | "korean" | "韩文" => Some(Language::Korean),
            "yue" | "cantonese" | "粤语" => Some(Language::Cantonese),
            "auto" | "多语种混合" => Some(Language::Auto),
            _ => None,
        }
    }

    /// Parse a language supported by the synthesis text frontend.
    pub fn parse_for_synthesis(value: &str) -> Result<Self> {
        let language = Self::parse(value).ok_or_else(|| Self::unsupported_synthesis(value))?;
        language.validate_synthesis()?;
        Ok(language)
    }

    pub(crate) fn validate_synthesis(self) -> Result<()> {
        match self {
            Self::Chinese | Self::English | Self::Auto => Ok(()),
            _ => Err(Self::unsupported_synthesis(self.code())),
        }
    }

    pub(crate) fn unsupported_synthesis(value: &str) -> Error {
        Error::TextError(format!(
            "unsupported synthesis language '{value}'; use Chinese (zh), English (en), or auto (zh/en)"
        ))
    }
}

/// Cooperative cancellation handle shared between a caller and an in-flight synthesis job.
///
/// Cloning a token creates another handle to the same underlying cancellation flag.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl CancelToken {
    /// Create a new uncancelled token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Signal cancellation to any decoding or synthesis loop polling this token.
    pub fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Returns `true` if [`CancelToken::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Returns `Err(Error::Cancelled)` if cancellation has been requested.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

pub(crate) fn check_cancelled(cancel: Option<&CancelToken>) -> Result<()> {
    match cancel {
        Some(token) => token.check(),
        None => Ok(()),
    }
}

/// Error types for the library
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Model loading failed: {0}")]
    ModelLoadError(String),

    #[error("Inference failed: {0}")]
    InferenceError(String),

    #[error("Inference cancelled")]
    Cancelled,

    #[error("Text processing failed: {0}")]
    TextError(String),

    #[error("Audio I/O failed: {0}")]
    AudioError(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("Candle error: {0}")]
    CandleError(#[from] candle_core::Error),
}

impl Error {
    /// Returns `true` when synthesis was cooperatively cancelled via [`CancelToken`].
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(doctest)]
#[doc = include_str!("../docs/API.md")]
pub struct ApiDocumentation;
