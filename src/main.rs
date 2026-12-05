//! GPT-SoVITS CLI binary entry point.

mod cli;
mod doctor;

#[cfg(feature = "http-api")]
mod server;

fn validate_bigvgan(path: Option<&std::path::Path>) -> Result<(), String> {
    if path.is_some_and(|path| !path.as_os_str().is_empty()) {
        return Err("BigVGAN is not wired into the active SoVITS synthesis path; remove --bigvgan-model or bigvgan_model from the voice profile".into());
    }
    Ok(())
}

fn main() {
    cli::run();
}
