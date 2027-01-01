use super::{convert_bert, convert_gpt, convert_hubert, convert_sovits};
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use gpt_sovits_rs::config::FlowVariant;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::NamedTempFile;

const DOWNLOADS: &str = include_str!("../../../examples/first-run/models.toml");
const VOICE: &str = include_str!("../../../examples/first-run/voice.json");
const MARKER: &str = ".gpt-sovits-demo";
const GPT_V2: &str = "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt";
const SOVITS_V2: &str = "gsv-v2final-pretrained/s2G2333k.pth";
const GPT_V3: &str = "s1v3.ckpt";
const SV: &str = "sv/pretrained_eres2netv2w24s4ep4.ckpt";
const REVISION: &str = "8f8857563c040d542de108a2c18b0425abd6c9c5";
const RECEIPT: &str = "download-sources.toml";
const OUTPUT_FILES: [&str; 7] = [
    "models/gpt-model.safetensors",
    "models/sovits-model.safetensors",
    "models/bert/bert.safetensors",
    "models/bert/tokenizer.json",
    "models/hubert/hubert.safetensors",
    "voices/demo/ref.wav",
    "voices/demo/voice.json",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
#[value(rename_all = "lower")]
enum Model {
    V2,
    V2Pro,
    V2ProPlus,
    V3,
    V4,
    V5Dev,
    V5Turbo,
}

impl Model {
    fn name(self) -> String {
        use clap::ValueEnum;
        self.to_possible_value().unwrap().get_name().to_owned()
    }

    fn needs_sv(self) -> bool {
        matches!(self, Self::V2Pro | Self::V2ProPlus)
    }

    fn sovits(self) -> &'static str {
        match self {
            Self::V2 => SOVITS_V2,
            Self::V2Pro => "v2Pro/s2Gv2Pro.pth",
            Self::V2ProPlus => "v2Pro/s2Gv2ProPlus.pth",
            Self::V3 => "s2Gv3.pth",
            Self::V4 => "gsv-v4-pretrained/s2Gv4.pth",
            Self::V5Dev => "gsv-v5-pretrained/s2Gv5dev.pth",
            Self::V5Turbo => "gsv-v5-pretrained/s2Gv5turbo.pth",
        }
    }

    fn manifest(self) -> Result<Manifest> {
        use super::flow_matching::{model_digest, vocoder_digest};
        let mut pinned: Manifest =
            toml::from_str(DOWNLOADS).context("Parse the pinned demo manifest")?;
        if self == Self::V2 {
            return Ok(pinned);
        }
        pinned
            .files
            .retain(|item| !matches!(item.path.as_str(), GPT_V2 | SOVITS_V2));
        let mut add = |path: &str, digest: &str| {
            pinned.files.push(Download {
                path: path.into(),
                sha256: digest.into(),
                url: format!("https://huggingface.co/lj1995/GPT-SoVITS/resolve/{REVISION}/{path}"),
                modelscope: Some(format!("https://www.modelscope.cn/models/AI-ModelScope/GPT-SoVITS/resolve/master/{path}")),
            });
        };
        add(
            GPT_V3,
            "87133414860ea14ff6620c483a3db5ed07b44be42e2c3fcdad65523a729a745a",
        );
        let mut flow = |variant, vocoder| {
            add(self.sovits(), model_digest(variant));
            add(vocoder, vocoder_digest(variant));
        };
        match self {
            Self::V2 => unreachable!("v2 uses the original manifest"),
            Self::V2Pro | Self::V2ProPlus => {
                let digest = if self == Self::V2Pro {
                    "0f8ead815234365edf045c6d86370ed6e4f440e8195be77ff0ea72684ad406a5"
                } else {
                    "d42a22bbbf65fb2bbdd45ad6a66841156977db45c7aabe0a6992ff378d9c7d3b"
                };
                add(self.sovits(), digest);
                add(
                    SV,
                    "4f5a0bf73c61eb41b174e1bb54e7ee3c83233892be8e0af1f187024e8e581a35",
                );
            }
            Self::V3 => flow(
                FlowVariant::V3,
                "models--nvidia--bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt",
            ),
            Self::V4 => flow(FlowVariant::V4, "gsv-v4-pretrained/vocoder.pth"),
            Self::V5Dev => flow(FlowVariant::V5Dev, "gsv-v5-pretrained/vocoder.pth"),
            Self::V5Turbo => flow(FlowVariant::V5Turbo, "gsv-v5-pretrained/vocoder.pth"),
        }
        Ok(pinned)
    }
}

#[derive(Args, Debug)]
pub(super) struct Options {
    /// Select one acoustic model. Use a different output directory for each model.
    #[arg(long, value_enum, default_value = "v2")]
    model: Model,
    /// Directory to create with the converted models and demo voice.
    #[arg(long, default_value = "demo-data")]
    output_dir: PathBuf,
    /// Read the original files from this directory without downloading.
    #[arg(long, conflicts_with = "cache_dir")]
    source_dir: Option<PathBuf>,
    /// Store downloaded original files in this directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Override the source URLs using a TOML file with the pinned demo hashes.
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Try ModelScope before the primary URL for the upstream models.
    #[arg(long)]
    modelscope: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    files: Vec<Download>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Download {
    path: String,
    sha256: String,
    url: String,
    modelscope: Option<String>,
}

impl Manifest {
    fn same_inputs(&self, pinned: &Self) -> bool {
        self.files.len() == pinned.files.len()
            && pinned.files.iter().all(|other| {
                self.files.iter().any(|file| {
                    other.path == file.path && other.sha256.eq_ignore_ascii_case(&file.sha256)
                })
            })
    }
}

pub(super) fn prepare(options: Options) -> Result<()> {
    let output = &options.output_dir;
    let model = options.model;
    let name = model.name();
    let pinned = model.manifest()?;
    let bundled = std::env::current_exe()?.with_file_name("models.toml");
    let manifest_path = match options.manifest {
        Some(path) => Some(path),
        None => (model == Model::V2 && bundled.try_exists()?).then_some(bundled),
    };
    let contents = match manifest_path {
        Some(path) => {
            fs::read_to_string(&path).with_context(|| format!("Read {}", path.display()))?
        }
        None if model == Model::V2 => DOWNLOADS.to_owned(),
        None => toml::to_string(&pinned)?,
    };
    let manifest: Manifest = toml::from_str(&contents).context("Parse the demo manifest")?;
    ensure!(
        manifest.same_inputs(&pinned),
        "The manifest must keep the public demo file paths and pinned SHA-256 hashes."
    );
    for file in &manifest.files {
        for url in std::iter::once(&file.url).chain(file.modelscope.iter()) {
            ensure!(
                url.starts_with("https://") && !url.contains(char::is_whitespace),
                "Expected an HTTPS URL for {}.",
                file.path
            );
        }
    }
    if output.try_exists()? {
        ensure!(
            is_prepared(output, model, &pinned),
            "The output directory already exists: {}. Choose a new --output-dir.",
            output.display()
        );
        println!(
            "The public {name} demo is already prepared in {}.",
            output.display()
        );
        return Ok(());
    }

    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let cache = options
        .cache_dir
        .unwrap_or_else(|| parent.join(".gpt-sovits-demo-source"));
    let source_dir = options.source_dir.as_deref().unwrap_or(&cache);
    for file in &manifest.files {
        let mirror = file.modelscope.as_deref().map(|url| ("ModelScope", url));
        let mut urls = [Some(("the primary source", file.url.as_str())), mirror];
        if options.modelscope && mirror.is_some() {
            urls.swap(0, 1);
        }
        prepare_source(
            &source_dir.join(&file.path),
            &file.sha256,
            urls.into_iter().flatten(),
            options.source_dir.is_none(),
        )?;
    }

    let staging = tempfile::Builder::new()
        .prefix(".prepare-demo-")
        .tempdir_in(parent)?;
    convert(source_dir, staging.path(), model)?;
    fs::write(staging.path().join(RECEIPT), contents)?;
    fs::write(
        staging.path().join(MARKER),
        format!("gpt-sovits-public-{name}-demo"),
    )?;
    if let Err(error) = fs::rename(staging.path(), output) {
        if !is_prepared(output, model, &pinned) {
            return Err(error)
                .with_context(|| format!("Install the demo into {}", output.display()));
        }
    } else {
        let _ = staging.keep();
    }
    println!("Prepared the public {name} demo in {}.", output.display());
    Ok(())
}

fn is_prepared(directory: &Path, model: Model, expected: &Manifest) -> bool {
    fs::read_to_string(directory.join(MARKER))
        .is_ok_and(|marker| marker.trim() == format!("gpt-sovits-public-{}-demo", model.name()))
        && (!model.needs_sv() || directory.join("models/sv/sv.safetensors").is_file())
        && fs::read_to_string(directory.join(RECEIPT))
            .ok()
            .and_then(|contents| toml::from_str::<Manifest>(&contents).ok())
            .is_some_and(|receipt| receipt.same_inputs(expected))
        && OUTPUT_FILES
            .iter()
            .all(|path| directory.join(path).is_file())
        // Earlier releases wrote demo profiles that merged short openings.
        && demo_voice(model).is_ok_and(|voice| {
            fs::read_to_string(directory.join("voices/demo/voice.json"))
                .is_ok_and(|current| current == voice)
        })
}

fn prepare_source<'a>(
    path: &Path,
    digest: &str,
    urls: impl Iterator<Item = (&'a str, &'a str)>,
    download: bool,
) -> Result<()> {
    if path.try_exists()? {
        verify(path, digest)?;
        println!("Verified {}", path.display());
        return Ok(());
    }
    ensure!(download, "Missing source file: {}", path.display());
    let parent = path.parent().context("Missing demo cache directory")?;
    fs::create_dir_all(parent)?;
    let partial = NamedTempFile::new_in(parent)?.into_temp_path();
    for (source, url) in urls {
        println!("Downloading {} from {source}", path.display());
        let status = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" })
            .args([
                "--fail",
                "--location",
                "--retry",
                "2",
                "--connect-timeout",
                "15",
                "--max-time",
                "1800",
                "--output",
            ])
            .arg(partial.as_os_str())
            .arg("--")
            .arg(url)
            .status()
            .context("Start curl. Install curl or supply verified files with --source-dir.")?;
        if !status.success() {
            eprintln!("Download failed with {status}.");
            continue;
        }
        if let Err(error) = verify(&partial, digest) {
            eprintln!("{error:#}");
            continue;
        }
        match partial.persist_noclobber(path) {
            Ok(_) => return Ok(()),
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                return verify(path, digest);
            }
            Err(error) => return Err(error.into()),
        }
    }
    bail!(
        "Could not obtain a verified copy of {}. See the model guide for --source-dir.",
        path.display()
    )
}

fn verify(path: &Path, expected: &str) -> Result<()> {
    let actual = super::sha256(path)?;
    ensure!(
        actual.eq_ignore_ascii_case(expected),
        "SHA-256 mismatch for {}. Check the source file before retrying.",
        path.display()
    );
    Ok(())
}

fn convert(source: &Path, stage: &Path, model: Model) -> Result<()> {
    convert_gpt(
        &source.join(if model == Model::V2 { GPT_V2 } else { GPT_V3 }),
        &stage.join("models/gpt-model.safetensors"),
    )?;
    convert_sovits(
        &source.join(model.sovits()),
        &stage.join("models/sovits-model.safetensors"),
        &Default::default(),
    )?;
    if model.needs_sv() {
        super::convert_sv_model(&source.join(SV), &stage.join("models/sv/sv.safetensors"))?;
    }
    convert_bert(
        &source.join("chinese-roberta-wwm-ext-large/pytorch_model.bin"),
        &stage.join("models/bert/bert.safetensors"),
    )?;
    convert_hubert(
        &source.join("chinese-hubert-base/pytorch_model.bin"),
        &stage.join("models/hubert/hubert.safetensors"),
    )?;
    fs::copy(
        source.join("chinese-roberta-wwm-ext-large/tokenizer.json"),
        stage.join("models/bert/tokenizer.json"),
    )?;
    fs::create_dir_all(stage.join("voices/demo"))?;
    fs::copy(
        source.join("reference.wav"),
        stage.join("voices/demo/ref.wav"),
    )?;
    fs::write(stage.join("voices/demo/voice.json"), demo_voice(model)?)?;
    Ok(())
}

fn demo_voice(model: Model) -> Result<String> {
    if model == Model::V2 {
        // v2 keeps its English profile. The template sets min_sentence_chars to 1, because
        // greedy sampling can otherwise run to the token cap after a short opening.
        return Ok(VOICE.to_owned());
    }
    let mut profile: serde_json::Value = serde_json::from_str(VOICE)?;
    // Greedy s1v3 can keep generating silence across sentence boundaries.
    profile["min_sentence_chars"] = 1.into();
    profile["prompt_language"] = "en".into();
    profile["language"] = "auto".into();
    Ok(serde_json::to_string_pretty(&profile)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;

    #[test]
    fn manifests_select_only_the_required_files_and_reject_duplicate_substitutions() {
        let original: Manifest = toml::from_str(DOWNLOADS).unwrap();
        for &model in Model::value_variants() {
            let pinned = model.manifest().unwrap();
            let has = |path| pinned.files.iter().any(|f| f.path == path);
            assert!(has(model.sovits()));
            assert_eq!(has(SV), model.needs_sv());
            assert_eq!(has(GPT_V3), model != Model::V2);
            assert_eq!(pinned.same_inputs(&original), model == Model::V2);
            assert_eq!(pinned.files.len(), if model == Model::V2 { 6 } else { 7 });
            for item in &pinned.files {
                assert!(item.path == "reference.wav" || item.url.ends_with(&item.path));
                assert_eq!(item.sha256.len(), 64);
            }
            let mut receipt: Manifest = toml::from_str(&toml::to_string(&pinned).unwrap()).unwrap();
            assert!(receipt.same_inputs(&pinned));
            receipt.files[0].path = receipt.files[1].path.clone();
            receipt.files[0].sha256 = receipt.files[1].sha256.clone();
            assert!(!receipt.same_inputs(&pinned));
        }
    }

    #[test]
    fn prepared_demo_requires_the_requested_model_and_a_complete_receipt() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path();
        let model = Model::V2ProPlus;
        let expected = model.manifest().unwrap();
        fs::write(path.join(MARKER), "gpt-sovits-public-v2proplus-demo").unwrap();
        fs::write(path.join(RECEIPT), toml::to_string(&expected).unwrap()).unwrap();
        for file in OUTPUT_FILES {
            let file = path.join(file);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, []).unwrap();
            if file.ends_with("voice.json") {
                fs::write(&file, demo_voice(model).unwrap()).unwrap();
            }
        }
        assert!(!is_prepared(path, model, &expected));
        fs::create_dir_all(path.join("models/sv")).unwrap();
        fs::write(path.join("models/sv/sv.safetensors"), []).unwrap();
        assert!(is_prepared(path, model, &expected));
        let merged = demo_voice(model)
            .unwrap()
            .replace("\"min_sentence_chars\": 1", "\"min_sentence_chars\": 12");
        fs::write(path.join("voices/demo/voice.json"), merged).unwrap();
        assert!(!is_prepared(path, model, &expected));
        fs::write(
            path.join("voices/demo/voice.json"),
            demo_voice(model).unwrap(),
        )
        .unwrap();
        assert!(!is_prepared(
            path,
            Model::V2,
            &Model::V2.manifest().unwrap()
        ));
        let mut incomplete = model.manifest().unwrap();
        incomplete.files.remove(0);
        incomplete
            .files
            .push(model.manifest().unwrap().files.pop().unwrap());
        fs::write(path.join(RECEIPT), toml::to_string(&incomplete).unwrap()).unwrap();
        assert!(!is_prepared(path, model, &expected));
    }

    #[test]
    fn demo_voices_keep_short_sentence_boundaries() {
        use gpt_sovits_rs::{Language, voice::VoiceDefaults, voice::VoiceProfile};
        assert_eq!(demo_voice(Model::V2).unwrap(), VOICE);
        let v2: VoiceProfile = serde_json::from_str(VOICE).unwrap();
        assert_eq!(VoiceDefaults::from_profile(Some(&v2)).min_sentence_chars, 1);
        let data: VoiceProfile =
            serde_json::from_str(&demo_voice(Model::V5Turbo).unwrap()).unwrap();
        let settings = VoiceDefaults::from_profile(Some(&data));
        assert!(settings.split_sentences);
        assert_eq!(settings.min_sentence_chars, 1);
        assert_eq!(settings.prompt_language, Language::English);
    }
}
