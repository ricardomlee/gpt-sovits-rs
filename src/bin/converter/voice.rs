use super::{
    ConvertedSovits, convert_gpt, convert_sovits, convert_sv_embedding, extract_sv_embedding,
};
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Args, Debug)]
pub(super) struct Options {
    /// Parent directory containing models/ and voices/.
    #[arg(long)]
    data_dir: PathBuf,
    /// New voice name (1-64 ASCII letters, digits, dashes, or underscores).
    #[arg(long)]
    voice: String,
    /// Path to the trained GPT .ckpt checkpoint.
    #[arg(long)]
    gpt: PathBuf,
    /// Path to the trained SoVITS .pth checkpoint.
    #[arg(long)]
    sovits: PathBuf,
    #[command(flatten)]
    options: super::SovitsOptions,
    /// Path to the 3-10 s reference WAV recording.
    #[arg(long)]
    reference_audio: PathBuf,
    /// Target synthesis language (zh, en, or auto).
    #[arg(long, default_value = "zh", value_parser = ["zh", "en", "auto"])]
    language: String,
    /// Reference transcript language (zh, en, or auto; defaults to --language).
    #[arg(long, value_parser = ["zh", "en", "auto"])]
    prompt_language: Option<String>,
    /// Exact transcript of --reference-audio.
    #[arg(long)]
    reference_text: String,
    /// Optional v2Pro speaker-verification .pt embedding matching --reference-audio.
    #[arg(long)]
    sv_embedding: Option<PathBuf>,
    /// Optional converted ERes2NetV2 sv.safetensors model to extract ref_sv.safetensors directly
    /// from --reference-audio (also auto-discovered at <data-dir>/models/sv/sv.safetensors for v2Pro).
    #[arg(long, conflicts_with = "sv_embedding")]
    sv_model: Option<PathBuf>,
}

#[derive(Serialize)]
struct VoiceProfileJson<'a> {
    reference_audio: &'a str,
    reference_text: &'a str,
    language: &'a str,
    prompt_language: &'a str,
    gpt_model: String,
    sovits_model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    sv_embedding: Option<&'a str>,
}

trait VoiceConverter {
    fn convert_gpt(&self, input: &Path, output: &Path) -> Result<()>;
    fn convert_sovits(&self, input: &Path, output: &Path) -> Result<ConvertedSovits>;
    fn convert_sv(&self, input: &Path, output: &Path) -> Result<()>;
    fn extract_sv(&self, sv_model: &Path, audio: &Path, output: &Path) -> Result<()>;
}

struct RealConverter<'a>(&'a super::SovitsOptions);

impl VoiceConverter for RealConverter<'_> {
    fn convert_gpt(&self, input: &Path, output: &Path) -> Result<()> {
        convert_gpt(input, output)
    }

    fn convert_sovits(&self, input: &Path, output: &Path) -> Result<ConvertedSovits> {
        convert_sovits(input, output, self.0)
    }

    fn convert_sv(&self, input: &Path, output: &Path) -> Result<()> {
        convert_sv_embedding(input, output)
    }

    fn extract_sv(&self, sv_model: &Path, audio: &Path, output: &Path) -> Result<()> {
        extract_sv_embedding(sv_model, audio, output)
    }
}

struct RollbackGuard {
    models_dir: Option<PathBuf>,
    voice_dir: Option<PathBuf>,
    committed: bool,
}

impl RollbackGuard {
    fn new() -> Self {
        Self {
            models_dir: None,
            voice_dir: None,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for RollbackGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Some(dir) = self.voice_dir.as_ref() {
            let _ = fs::remove_dir_all(dir);
        }
        if let Some(dir) = self.models_dir.as_ref() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

pub(super) fn prepare(options: Options) -> Result<()> {
    let profile = prepare_with(&options, &RealConverter(&options.options))?;
    println!("Prepared {}", profile.display());
    Ok(())
}

fn validate_voice_name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let valid = (1..=64).contains(&name.len())
        && chars.next().is_some_and(|ch| ch.is_ascii_alphanumeric())
        && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_');
    ensure!(
        valid,
        "VOICE must be 1-64 ASCII letters, digits, dashes, or underscores, starting with a letter or digit."
    );
    Ok(())
}

fn validate_language(label: &str, value: &str) -> Result<()> {
    ensure!(
        matches!(value, "zh" | "en" | "auto"),
        "{label} must be zh, en, or auto (got '{value}')."
    );
    Ok(())
}

fn validate_input_file(path: &Path) -> Result<()> {
    let metadata = fs::metadata(path)
        .with_context(|| format!("Missing or unreadable input: {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() > 0,
        "Input must be a non-empty file: {}",
        path.display()
    );
    Ok(())
}

fn ensure_non_empty_output(path: &Path, label: &str) -> Result<()> {
    let size = fs::metadata(path)
        .map(|meta| meta.len())
        .unwrap_or_default();
    ensure!(size > 0, "The converter did not write {label}.");
    Ok(())
}

fn prepare_with(options: &Options, converter: &dyn VoiceConverter) -> Result<PathBuf> {
    ensure!(
        !options.data_dir.as_os_str().is_empty(),
        "--data-dir must not be empty."
    );
    validate_voice_name(&options.voice)?;
    validate_language("--language", &options.language)?;
    let prompt_language = options
        .prompt_language
        .as_deref()
        .unwrap_or(&options.language);
    validate_language("--prompt-language", prompt_language)?;
    ensure!(
        options.reference_text.chars().any(|ch| !ch.is_whitespace()),
        "--reference-text must contain the reference transcript."
    );

    validate_input_file(&options.gpt)?;
    validate_input_file(&options.sovits)?;
    validate_input_file(&options.reference_audio)?;
    if let Some(sv) = options.sv_embedding.as_ref() {
        validate_input_file(sv)?;
    }
    if let Some(sv_model) = options.sv_model.as_ref() {
        validate_input_file(sv_model)?;
    }

    let models_root = options.data_dir.join("models");
    let voices_root = options.data_dir.join("voices");
    let models_dir = models_root.join(&options.voice);
    let voice_dir = voices_root.join(&options.voice);
    for dir in [&models_dir, &voice_dir] {
        if fs::symlink_metadata(dir).is_ok() {
            bail!(
                "Voice path already exists: {}. Choose a new --voice name.",
                dir.display()
            );
        }
    }

    fs::create_dir_all(&models_root)
        .with_context(|| format!("Create {}", models_root.display()))?;
    fs::create_dir_all(&voices_root)
        .with_context(|| format!("Create {}", voices_root.display()))?;

    let mut guard = RollbackGuard::new();
    fs::create_dir(&models_dir).with_context(|| format!("Create {}", models_dir.display()))?;
    guard.models_dir = Some(models_dir.clone());
    fs::create_dir(&voice_dir).with_context(|| format!("Create {}", voice_dir.display()))?;
    guard.voice_dir = Some(voice_dir.clone());

    let gpt_out = models_dir.join("gpt.safetensors");
    let sovits_out = models_dir.join("sovits.safetensors");
    converter.convert_gpt(&options.gpt, &gpt_out)?;
    let info = converter.convert_sovits(&options.sovits, &sovits_out)?;
    ensure!(
        !info.flow_matching || (options.sv_embedding.is_none() && options.sv_model.is_none()),
        "v3/v4/v5 voices use the reference waveform. Remove --sv-embedding and --sv-model"
    );
    ensure_non_empty_output(&gpt_out, "the GPT model")?;
    ensure_non_empty_output(&sovits_out, "the SoVITS model")?;

    let ref_out = voice_dir.join("ref.wav");
    fs::copy(&options.reference_audio, &ref_out)
        .with_context(|| format!("Copy reference audio to {}", ref_out.display()))?;

    let sv_field = if let Some(sv_in) = options.sv_embedding.as_ref() {
        let sv_out = voice_dir.join("ref_sv.safetensors");
        converter.convert_sv(sv_in, &sv_out)?;
        ensure_non_empty_output(&sv_out, "the SV embedding")?;
        Some("ref_sv.safetensors")
    } else if let Some(sv_model) =
        resolve_sv_model_for_voice(options.sv_model.as_deref(), &models_root, info.requires_sv)
    {
        let sv_out = voice_dir.join("ref_sv.safetensors");
        converter.extract_sv(&sv_model, &ref_out, &sv_out)?;
        ensure_non_empty_output(&sv_out, "the extracted SV embedding")?;
        Some("ref_sv.safetensors")
    } else {
        None
    };

    let profile = VoiceProfileJson {
        reference_audio: "ref.wav",
        reference_text: &options.reference_text,
        language: &options.language,
        prompt_language,
        gpt_model: format!("{}/gpt.safetensors", options.voice),
        sovits_model: format!("{}/sovits.safetensors", options.voice),
        sv_embedding: sv_field,
    };
    let json = serde_json::to_string_pretty(&profile)?;
    let temp_profile = voice_dir.join(".voice.json.tmp");
    let final_profile = voice_dir.join("voice.json");
    fs::write(&temp_profile, format!("{json}\n"))
        .with_context(|| format!("Write {}", temp_profile.display()))?;
    fs::rename(&temp_profile, &final_profile)
        .with_context(|| format!("Commit {}", final_profile.display()))?;
    guard.commit();
    Ok(final_profile)
}

fn resolve_sv_model_for_voice(
    explicit: Option<&Path>,
    models_root: &Path,
    sovits_requires_sv: bool,
) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_path_buf());
    }
    if !sovits_requires_sv {
        return None;
    }
    ["sv/sv.safetensors", "sv.safetensors"]
        .into_iter()
        .map(|candidate| models_root.join(candidate))
        .find(|path| path.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpt_sovits_rs::voice::LoadedVoiceProfile;

    struct FakeConverter {
        fail_stage: Option<&'static str>,
        v2pro: bool,
    }

    impl FakeConverter {
        fn ok() -> Self {
            Self {
                fail_stage: None,
                v2pro: false,
            }
        }
    }

    impl VoiceConverter for FakeConverter {
        fn convert_gpt(&self, _input: &Path, output: &Path) -> Result<()> {
            if self.fail_stage == Some("gpt") {
                fs::write(output.with_extension("safetensors.tmp"), b"partial")?;
                bail!("simulated gpt failure");
            }
            fs::write(output, b"gpt")?;
            Ok(())
        }

        fn convert_sovits(&self, _input: &Path, output: &Path) -> Result<ConvertedSovits> {
            if self.fail_stage == Some("sovits") {
                fs::write(output.with_extension("safetensors.tmp"), b"partial")?;
                bail!("simulated sovits failure");
            }
            fs::write(output, b"sovits")?;
            Ok(ConvertedSovits {
                requires_sv: self.v2pro,
                flow_matching: false,
            })
        }

        fn convert_sv(&self, _input: &Path, output: &Path) -> Result<()> {
            if self.fail_stage == Some("sv") {
                fs::write(output.with_extension("safetensors.tmp"), b"partial")?;
                bail!("simulated sv failure");
            }
            fs::write(output, b"sv")?;
            Ok(())
        }

        fn extract_sv(&self, _sv_model: &Path, _audio: &Path, output: &Path) -> Result<()> {
            if self.fail_stage == Some("extract_sv") {
                bail!("simulated extract_sv failure");
            }
            fs::write(output, b"extracted-sv")?;
            Ok(())
        }
    }

    fn fixture_options(root: &Path, voice: &str, with_sv: bool) -> Options {
        let inputs = root.join("inputs");
        fs::create_dir_all(&inputs).unwrap();
        let gpt = inputs.join("model.ckpt");
        let sovits = inputs.join("model.pth");
        let reference_audio = inputs.join("ref audio.wav");
        let sv = inputs.join("ref audio.wav.pt");
        for file in [&gpt, &sovits, &reference_audio, &sv] {
            fs::write(file, b"fixture").unwrap();
        }
        Options {
            data_dir: root.join("data with spaces"),
            voice: voice.to_string(),
            gpt,
            sovits,
            options: Default::default(),
            reference_audio,
            language: "en".to_string(),
            prompt_language: Some("zh".to_string()),
            reference_text: "A \"quote\" and a backslash \\.\nSecond line.".to_string(),
            sv_embedding: with_sv.then_some(sv),
            sv_model: None,
        }
    }

    #[test]
    fn prepares_v2pro_voice_and_loads_with_voice_loader() {
        let temp = tempfile::tempdir().unwrap();
        let options = fixture_options(temp.path(), "custom-v2pro", true);
        let profile_path = prepare_with(&options, &FakeConverter::ok()).unwrap();
        assert!(profile_path.is_file());

        let loaded =
            LoadedVoiceProfile::load("custom-v2pro", &options.data_dir.join("voices")).unwrap();
        assert_eq!(loaded.profile.language.as_deref(), Some("en"));
        assert_eq!(loaded.profile.prompt_language.as_deref(), Some("zh"));
        assert_eq!(
            loaded.profile.reference_text.as_deref(),
            Some(options.reference_text.as_str())
        );
        assert_eq!(loaded.profile.reference_audio.as_deref(), Some("ref.wav"));
        assert_eq!(
            loaded.profile.sv_embedding.as_deref(),
            Some("ref_sv.safetensors")
        );
        assert_eq!(
            loaded.profile.gpt_model.as_deref(),
            Some("custom-v2pro/gpt.safetensors")
        );
        assert_eq!(
            loaded.profile.sovits_model.as_deref(),
            Some("custom-v2pro/sovits.safetensors")
        );
        assert_eq!(
            fs::read(options.data_dir.join("voices/custom-v2pro/ref.wav")).unwrap(),
            b"fixture"
        );
        assert_eq!(
            fs::read(
                options
                    .data_dir
                    .join("voices/custom-v2pro/ref_sv.safetensors")
            )
            .unwrap(),
            b"sv"
        );
    }

    #[test]
    fn prepares_v2_voice_without_sv_embedding() {
        let temp = tempfile::tempdir().unwrap();
        let mut options = fixture_options(temp.path(), "plain_v2", false);
        options.prompt_language = None;
        // Even if models/sv/sv.safetensors exists, plain v2 checkpoints skip SV extraction.
        let sv_model = options.data_dir.join("models/sv/sv.safetensors");
        fs::create_dir_all(sv_model.parent().unwrap()).unwrap();
        fs::write(&sv_model, b"sv-model").unwrap();

        let profile_path = prepare_with(&options, &FakeConverter::ok()).unwrap();
        let raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
        assert!(raw.get("sv_embedding").is_none());
        assert_eq!(raw["language"], "en");
        assert_eq!(raw["prompt_language"], "en");
    }

    #[test]
    fn auto_extracts_sv_embedding_for_v2pro_when_sv_model_is_discovered() {
        let temp = tempfile::tempdir().unwrap();
        let options = fixture_options(temp.path(), "auto_v2pro", false);
        let sv_model = options.data_dir.join("models/sv/sv.safetensors");
        fs::create_dir_all(sv_model.parent().unwrap()).unwrap();
        fs::write(&sv_model, b"sv-model").unwrap();

        let profile_path = prepare_with(
            &options,
            &FakeConverter {
                fail_stage: None,
                v2pro: true,
            },
        )
        .unwrap();
        let raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
        assert_eq!(raw["sv_embedding"], "ref_sv.safetensors");
        assert_eq!(
            fs::read(
                options
                    .data_dir
                    .join("voices/auto_v2pro/ref_sv.safetensors")
            )
            .unwrap(),
            b"extracted-sv"
        );
    }

    #[test]
    fn extracts_sv_embedding_with_explicit_sv_model_and_rolls_back_on_error() {
        let temp = tempfile::tempdir().unwrap();
        let sv_model = temp.path().join("inputs/sv.safetensors");
        let mut options = fixture_options(temp.path(), "explicit_sv", false);
        fs::write(&sv_model, b"sv-model").unwrap();
        options.sv_model = Some(sv_model);

        let err = prepare_with(
            &options,
            &FakeConverter {
                fail_stage: Some("extract_sv"),
                v2pro: true,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("simulated extract_sv failure"));
        assert!(!options.data_dir.join("models/explicit_sv").exists());
        assert!(!options.data_dir.join("voices/explicit_sv").exists());

        let profile_path = prepare_with(&options, &FakeConverter::ok()).unwrap();
        let raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
        assert_eq!(raw["sv_embedding"], "ref_sv.safetensors");
    }

    #[test]
    fn rolls_back_created_directories_on_conversion_failure() {
        let temp = tempfile::tempdir().unwrap();
        let options = fixture_options(temp.path(), "broken", true);
        let err = prepare_with(
            &options,
            &FakeConverter {
                fail_stage: Some("sv"),
                v2pro: true,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("simulated sv failure"));
        assert!(!options.data_dir.join("models/broken").exists());
        assert!(!options.data_dir.join("voices/broken").exists());
    }

    #[test]
    fn refuses_to_overwrite_existing_voice() {
        let temp = tempfile::tempdir().unwrap();
        let options = fixture_options(temp.path(), "existing", false);
        let profile_path = prepare_with(&options, &FakeConverter::ok()).unwrap();
        let original = fs::read_to_string(&profile_path).unwrap();

        let err = prepare_with(&options, &FakeConverter::ok()).unwrap_err();
        assert!(err.to_string().contains("Voice path already exists"));
        assert_eq!(fs::read_to_string(&profile_path).unwrap(), original);
    }

    #[test]
    fn rejects_invalid_names_languages_and_blank_text() {
        let temp = tempfile::tempdir().unwrap();
        for bad_name in ["", "-leading-dash", "has space", "../escape"] {
            let options = fixture_options(temp.path(), bad_name, false);
            assert!(prepare_with(&options, &FakeConverter::ok()).is_err());
        }

        let mut blank = fixture_options(temp.path(), "valid", false);
        blank.reference_text = "   \n\t ".to_string();
        assert!(prepare_with(&blank, &FakeConverter::ok()).is_err());

        let mut bad_lang = fixture_options(temp.path(), "valid2", false);
        bad_lang.language = "ja".to_string();
        assert!(prepare_with(&bad_lang, &FakeConverter::ok()).is_err());
    }
}
