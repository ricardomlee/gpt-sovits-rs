//! First-run fixtures and preparation safety; no network or Docker in normal tests.

use std::path::Path;

fn check_wav(path: &Path) {
    check_wav_at_rate(path, 32_000);
}

fn check_wav_at_rate(path: &Path, sample_rate: u32) {
    let mut reader = hound::WavReader::open(path).expect("a complete WAV, not an HTTP error body");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1);
    assert_eq!(spec.sample_rate, sample_rate);
    assert_eq!(spec.bits_per_sample, 16);
    let samples: Vec<f64> = reader
        .samples::<i16>()
        .map(|s| f64::from(s.unwrap()) / 32768.0)
        .collect();
    let seconds = samples.len() as f64 / f64::from(spec.sample_rate);
    assert!((2.0..30.0).contains(&seconds), "duration: {seconds}");
    let rms = (samples.iter().map(|v| v * v).sum::<f64>() / samples.len() as f64).sqrt();
    assert!(rms > 0.001, "silent output: RMS {rms}");
    let clipped = samples.iter().filter(|v| v.abs() >= 0.999).count();
    assert!(clipped as f64 / (samples.len() as f64) < 0.01);
    println!("{}: {seconds:.2}s, RMS {rms:.4}", path.display());
}

#[test]
fn comparison_samples_use_the_native_model_rates() {
    for (id, rate) in [
        ("v2proplus", 32_000),
        ("v3", 24_000),
        ("v4", 48_000),
        ("v5dev", 48_000),
        ("v5turbo", 48_000),
    ] {
        check_wav_at_rate(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("examples/samples/model-{id}.wav")),
            rate,
        );
    }
}

#[test]
fn public_sample_is_real_non_silent_audio() {
    for name in [
        "local-assistant-en.wav",
        "local-assistant-zh.wav",
        "sun-greeting.wav",
        "sun-zh.wav",
    ] {
        check_wav(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("examples/samples")
                .join(name),
        );
    }
}

#[test]
#[ignore = "requires a completed HTTP request; set FIRST_RUN_WAV to the response path"]
fn generated_http_audio_is_valid() {
    let rate = std::env::var("FIRST_RUN_SAMPLE_RATE")
        .map(|value| {
            value
                .parse()
                .expect("FIRST_RUN_SAMPLE_RATE must be an integer")
        })
        .unwrap_or(32_000);
    check_wav_at_rate(Path::new(&std::env::var("FIRST_RUN_WAV").unwrap()), rate);
}

#[test]
fn demo_fixtures_match_the_voice_loader() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::create_dir(temp.path().join("demo")).unwrap();
    std::fs::write(
        temp.path().join("demo/voice.json"),
        include_str!("../examples/first-run/voice.json"),
    )
    .unwrap();
    let voice = gpt_sovits_rs::voice::LoadedVoiceProfile::load("demo", temp.path()).unwrap();
    assert_eq!(voice.profile.language.as_deref(), Some("en"));
    assert_eq!(voice.profile.top_k, Some(1));
    assert_eq!(voice.profile.min_sentence_chars, Some(1));
    assert_eq!(voice.profile.reference_audio.as_deref(), Some("ref.wav"));
    let request: serde_json::Value =
        serde_json::from_str(include_str!("../examples/first-run/request.json")).unwrap();
    assert_eq!(request["voice"], "demo");
    assert!(!request["text"].as_str().unwrap().is_empty());
    let manifest: toml::Value =
        toml::from_str(include_str!("../examples/first-run/models.toml")).unwrap();
    let rows = manifest["files"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    for row in rows {
        let path = row["path"].as_str().unwrap();
        let hash = row["sha256"].as_str().unwrap();
        let url = row["url"].as_str().unwrap();
        if path == "reference.wav" {
            assert!(row.get("modelscope").is_none());
        } else {
            let mirror = row["modelscope"].as_str().unwrap();
            assert!(
                mirror.starts_with("https://www.modelscope.cn/models/AI-ModelScope/GPT-SoVITS/")
            );
            assert!(mirror.ends_with(path));
        }
        assert_eq!(hash.len(), 64);
        assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(
            Path::new(path)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        );
        assert!(url.starts_with("https://"));
        assert!(!url.contains("/main/"));
    }
}

#[cfg(unix)]
mod preparation {
    use std::{fs, os::unix::fs::PermissionsExt, path::PathBuf, process::Command};

    struct Fixture {
        root: tempfile::TempDir,
        destination: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let bin = root.path().join("bin");
            fs::create_dir(&bin).unwrap();
            let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/first-run");
            for file in ["prepare.sh", "voice.json", "compose.yml", "request.json"] {
                fs::copy(source.join(file), root.path().join(file)).unwrap();
            }
            let manifest = fs::read_to_string(source.join("models.toml")).unwrap();
            let fixture = manifest
                .lines()
                .map(|line| {
                    if line.starts_with("sha256 = ") {
                        "sha256 = \"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\""
                    } else {
                        line
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            fs::write(root.path().join("models.toml"), fixture).unwrap();
            let docker = r#"#!/usr/bin/env bash
set -eu
printf '%s\n' "$*" >> "$TEST_LOG"
if [[ "$1" == info ]]; then printf '%s\n' "${TEST_PLATFORM:-linux/x86_64}"; exit 0; fi
if [[ "$1" == image && ${MISSING_IMAGE:-0} == 1 ]]; then exit 1; fi
[[ "$1" != run ]] && exit 0
if [[ "$*" == *" prepare-demo --help" ]]; then
  [[ ${HAS_RUST_PREPARE:-0} == 1 ]]
  exit
fi
models=''
demo=''
previous=''
for arg in "$@"; do
  if [[ "$previous" == --volume && "$arg" == *:/models ]]; then models=${arg%:/models}; fi
  if [[ "$previous" == --volume && "$arg" == *:/demo ]]; then demo=${arg%:/demo}; fi
  previous=$arg
done
if [[ -n "$demo" ]]; then
  mkdir -p "$demo/demo-data/models" "$demo/demo-data/voices"
  exit 0
fi
if [[ -n "$models" ]]; then
  [[ ${FAIL_CONVERSION:-0} == 1 ]] && exit 9
  output=${!#}
  printf converted > "$models/${output#/models/}"
fi
exit 0
"#;
            let curl = r#"#!/usr/bin/env bash
set -eu
printf 'download\nsource %s\n' "${!#}" >> "$TEST_LOG"
content=${DOWNLOAD_CONTENT:-abc}
if [[ ${BAD_MIRROR:-0} == 1 && ${!#} == https://www.modelscope.cn/* ]]; then content=wrong; fi
while [[ $# -gt 0 ]]; do
  if [[ "$1" == --output ]]; then printf '%s' "$content" > "$2"; exit 0; fi
  shift
done
exit 2
"#;
            for (name, content) in [("docker", docker), ("curl", curl)] {
                let path = bin.join(name);
                fs::write(&path, content).unwrap();
                fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            }
            let destination = root.path().join("demo with spaces");
            Self { root, destination }
        }

        fn command(&self) -> Command {
            let mut cmd = Command::new("bash");
            cmd.arg(self.root.path().join("prepare.sh"))
                .arg(&self.destination)
                .env("TEST_LOG", self.root.path().join("commands.log"))
                .env_remove("FAIL_CONVERSION")
                .env_remove("DOWNLOAD_CONTENT")
                .env_remove("TEST_PLATFORM")
                .env_remove("DEMO_IMAGE")
                .env_remove("DEMO_PULL_POLICY")
                .env_remove("DEMO_MODEL_SOURCE")
                .env_remove("BAD_MIRROR")
                .env_remove("HAS_RUST_PREPARE")
                .env_remove("MISSING_IMAGE")
                .env(
                    "PATH",
                    format!(
                        "{}:{}",
                        self.root.path().join("bin").display(),
                        std::env::var("PATH").unwrap()
                    ),
                );
            cmd
        }

        fn log(&self) -> String {
            fs::read_to_string(self.root.path().join("commands.log")).unwrap()
        }
    }

    #[test]
    fn rejects_a_mirror_checksum_mismatch_and_downloads_from_the_other_source() {
        let f = Fixture::new();
        let result = f
            .command()
            .env("DEMO_MODEL_SOURCE", "modelscope")
            .env("BAD_MIRROR", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let log = f.log();
        let sources: Vec<_> = log
            .lines()
            .filter_map(|line| line.strip_prefix("source "))
            .collect();
        assert_eq!(sources.len(), 11);
        for [mirror, upstream] in sources[..10].as_chunks::<2>().0 {
            assert!(mirror.starts_with("https://www.modelscope.cn/"));
            assert!(upstream.starts_with("https://huggingface.co/"));
        }
    }

    #[test]
    fn current_image_runs_the_rust_preparer_and_points_compose_to_its_output() {
        let f = Fixture::new();
        let result = f
            .command()
            .env("HAS_RUST_PREPARE", "1")
            .env("DEMO_MODEL_SOURCE", "modelscope")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let log = f.log();
        assert!(log.contains("prepare-demo --manifest /models.toml --output-dir /demo/demo-data --cache-dir /demo/source --modelscope"));
        assert!(log.contains("/demo-data/models:/app/models:ro"));
        assert!(!log.lines().any(|line| line == "download"));
        assert!(
            fs::read_to_string(f.destination.join(".env"))
                .unwrap()
                .contains("DEMO_DATA_DIR=./demo-data\n")
        );
    }

    #[test]
    fn candidate_image_is_used_for_conversion_doctor_and_saved_compose_config() {
        let f = Fixture::new();
        let result = f
            .command()
            .env("DEMO_IMAGE", "gpt-sovits:candidate")
            .env("DEMO_PULL_POLICY", "never")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let log = f.log();
        assert!(log.contains("image inspect gpt-sovits:candidate"));
        assert!(!log.lines().any(|line| line.starts_with("pull ")));
        for line in log.lines().filter(|line| line.starts_with("run ")) {
            assert!(line.contains("gpt-sovits:candidate"), "{line}");
        }
        assert_eq!(
            fs::read_to_string(f.destination.join(".env")).unwrap(),
            "DEMO_IMAGE=gpt-sovits:candidate\nDEMO_PULL_POLICY=never\n"
        );
    }

    #[test]
    fn invalid_candidate_configuration_fails_before_downloads() {
        for (key, value) in [
            ("DEMO_IMAGE", "image\nINJECT=value"),
            ("DEMO_IMAGE", "$(command)"),
            ("DEMO_PULL_POLICY", "sometimes"),
        ] {
            let f = Fixture::new();
            assert!(
                !f.command()
                    .env(key, value)
                    .output()
                    .unwrap()
                    .status
                    .success()
            );
            assert!(!f.destination.exists());
        }
    }

    #[test]
    fn unavailable_local_candidate_fails_before_downloads() {
        let f = Fixture::new();
        assert!(
            !f.command()
                .env("DEMO_IMAGE", "missing:candidate")
                .env("DEMO_PULL_POLICY", "never")
                .env("MISSING_IMAGE", "1")
                .output()
                .unwrap()
                .status
                .success()
        );
        assert!(!f.destination.exists());
        assert!(!f.log().contains("download"));
    }

    #[test]
    fn prepares_all_models_and_reuses_verified_downloads() {
        let f = Fixture::new();
        for _ in 0..2 {
            let result = f.command().output().unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(!f.destination.join(".prepare-lock").exists());
        }
        assert_eq!(f.log().lines().filter(|s| *s == "download").count(), 6);
        assert_eq!(f.log().matches(" /source/").count(), 8);
        assert_eq!(f.log().matches("--doctor").count(), 2);
        assert_eq!(
            fs::read_to_string(f.destination.join(".env")).unwrap(),
            "DEMO_IMAGE=ghcr.io/ricardomlee/gpt-sovits-rs:latest\nDEMO_PULL_POLICY=missing\n"
        );
        for path in [
            "models/gpt-model.safetensors",
            "models/sovits-model.safetensors",
            "models/bert/bert.safetensors",
            "models/bert/tokenizer.json",
            "models/hubert/hubert.safetensors",
            "voices/demo/ref.wav",
            "voices/demo/voice.json",
            "compose.yml",
            "request.json",
        ] {
            assert!(f.destination.join(path).is_file(), "{path}");
        }
    }

    #[test]
    fn refuses_an_existing_deployment() {
        let f = Fixture::new();
        fs::create_dir(&f.destination).unwrap();
        fs::write(f.destination.join("voice.json"), "private").unwrap();
        assert!(!f.command().output().unwrap().status.success());
        assert!(!f.log().contains("download"));
        assert_eq!(
            fs::read_to_string(f.destination.join("voice.json")).unwrap(),
            "private"
        );
    }

    #[test]
    fn checksum_failure_never_reaches_conversion() {
        let f = Fixture::new();
        assert!(
            !f.command()
                .env("DOWNLOAD_CONTENT", "corrupt")
                .output()
                .unwrap()
                .status
                .success()
        );
        assert!(!f.log().contains(" /source/"));
        assert!(!f.destination.join(".prepare-lock").exists());
        assert!(f.command().output().unwrap().status.success());
    }

    #[test]
    fn conversion_failure_can_be_retried() {
        let f = Fixture::new();
        assert!(
            !f.command()
                .env("FAIL_CONVERSION", "1")
                .output()
                .unwrap()
                .status
                .success()
        );
        assert!(!f.destination.join("models/gpt-model.safetensors").exists());
        assert!(!f.destination.join(".prepare-lock").exists());
        assert!(f.command().output().unwrap().status.success());
    }

    #[test]
    fn corrupted_cached_file_is_not_reused_or_silently_replaced() {
        let f = Fixture::new();
        assert!(f.command().output().unwrap().status.success());
        let reference = f.destination.join("source/reference.wav");
        fs::write(&reference, "changed").unwrap();
        let before = f.log().matches(" /source/").count();
        assert!(!f.command().output().unwrap().status.success());
        assert_eq!(f.log().matches(" /source/").count(), before);
        assert_eq!(fs::read_to_string(reference).unwrap(), "changed");
    }

    #[test]
    fn refuses_a_second_preparation_and_preserves_its_lock() {
        let f = Fixture::new();
        fs::create_dir_all(f.destination.join(".prepare-lock")).unwrap();
        fs::write(
            f.destination.join(".gpt-sovits-demo"),
            "gpt-sovits-public-v2-demo\n",
        )
        .unwrap();
        assert!(!f.command().output().unwrap().status.success());
        assert!(f.destination.join(".prepare-lock").is_dir());
        assert!(!f.log().contains("download"));
    }

    #[test]
    fn refuses_unknown_marker() {
        let f = Fixture::new();
        fs::create_dir_all(&f.destination).unwrap();
        fs::write(f.destination.join(".gpt-sovits-demo"), "other project").unwrap();
        assert!(!f.command().output().unwrap().status.success());
        assert!(!f.log().contains("download"));
    }

    #[test]
    fn unsupported_platform_fails_before_downloads() {
        let f = Fixture::new();
        assert!(
            !f.command()
                .env("TEST_PLATFORM", "linux/aarch64")
                .output()
                .unwrap()
                .status
                .success()
        );
        assert!(!f.destination.exists());
        assert!(!f.log().contains("download"));
    }
}
