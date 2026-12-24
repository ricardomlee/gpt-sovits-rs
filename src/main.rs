//! GPT-SoVITS CLI binary entry point.

mod cli;
mod doctor;
mod model_info;

#[cfg(feature = "http-api")]
mod server;

fn validate_bigvgan(path: Option<&std::path::Path>) -> Result<(), String> {
    if path.is_some_and(|path| !path.as_os_str().is_empty()) {
        return Err("External BigVGAN paths are unsupported. Bundle v3 with gpt-sovits-convert sovits --vocoder <path> and remove --bigvgan-model or bigvgan_model".into());
    }
    Ok(())
}

fn main() {
    cli::run();
}
