use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor, pickle::PthTensors};
use clap::{Parser, Subcommand};
use safetensors::tensor::serialize_to_file;
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
#[path = "converter/flow_matching.rs"]
mod flow_matching;

#[cfg(not(target_arch = "wasm32"))]
#[path = "converter/demo.rs"]
mod demo;

#[cfg(not(target_arch = "wasm32"))]
#[path = "converter/voice.rs"]
mod voice;

#[derive(Parser, Debug)]
#[command(name = "gpt-sovits-convert")]
#[command(author = "GPT-SoVITS Rust Contributors")]
#[command(version)]
#[command(about = "Convert GPT-SoVITS PyTorch checkpoints to safetensors")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Download, verify and convert a public demo (v2 by default).
    #[cfg(not(target_arch = "wasm32"))]
    PrepareDemo(demo::Options),
    /// Convert GPT and SoVITS checkpoints and assemble a voice profile directory.
    #[cfg(not(target_arch = "wasm32"))]
    PrepareVoice(voice::Options),
    /// Convert a GPT semantic model .ckpt to safetensors.
    Gpt {
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Convert a SoVITS .pth checkpoint to safetensors.
    Sovits {
        #[command(flatten)]
        options: SovitsOptions,
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Convert Chinese RoBERTa pytorch_model.bin to safetensors.
    Bert {
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Convert Chinese HuBERT pytorch_model.bin to safetensors.
    Hubert {
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Convert a v2Pro speaker-verification embedding .pt to safetensors.
    Sv { embedding: PathBuf, output: PathBuf },
    /// Convert the upstream ERes2NetV2 SV checkpoint (.ckpt) to safetensors.
    SvModel {
        checkpoint: PathBuf,
        output: PathBuf,
    },
    /// Extract a v2Pro [1, 20480] SV embedding safetensors directly from a reference WAV.
    #[cfg(not(target_arch = "wasm32"))]
    ExtractSv {
        /// Path to the converted ERes2NetV2 sv.safetensors model.
        #[arg(long)]
        sv_model: PathBuf,
        /// Path to the reference WAV recording.
        #[arg(long)]
        audio: PathBuf,
        /// Output path for the extracted SV embedding safetensors.
        #[arg(long)]
        output: PathBuf,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        #[cfg(not(target_arch = "wasm32"))]
        Command::PrepareDemo(options) => demo::prepare(options),
        #[cfg(not(target_arch = "wasm32"))]
        Command::PrepareVoice(options) => voice::prepare(options),
        Command::Gpt { checkpoint, output } => convert_gpt(&checkpoint, &output),
        Command::Sovits {
            checkpoint,
            output,
            options,
        } => convert_sovits(&checkpoint, &output, &options).map(drop),
        Command::Bert { checkpoint, output } => convert_bert(&checkpoint, &output),
        Command::Hubert { checkpoint, output } => convert_hubert(&checkpoint, &output),
        Command::Sv { embedding, output } => convert_sv_embedding(&embedding, &output),
        Command::SvModel { checkpoint, output } => convert_sv_model(&checkpoint, &output),
        #[cfg(not(target_arch = "wasm32"))]
        Command::ExtractSv {
            sv_model,
            audio,
            output,
        } => extract_sv_embedding(&sv_model, &audio, &output),
    }
}

#[derive(clap::Args, Debug, Default)]
struct SovitsOptions {
    /// Official vocoder.pth (v4/v5) or bigvgan_generator.pt (v3). Auto-detected next to the base model.
    #[arg(long)]
    vocoder: Option<PathBuf>,
    /// Original official SoVITS .pth to merge with an upstream LoRA checkpoint.
    #[arg(long)]
    base_sovits: Option<PathBuf>,
    /// Acoustic version for a full fine-tune with an unknown digest.
    #[arg(long, value_enum)]
    sovits_version: Option<gpt_sovits_rs::config::FlowVariant>,
}

fn convert_gpt(input: &Path, output: &Path) -> Result<()> {
    let prepared = PreparedCheckpoint::open(input)?;
    let weights = read_state_dict(prepared.path(), &["weight", "state_dict", ""])?;
    find_tensor(&weights, "model.ar_text_embedding.word_embeddings.weight")?;
    let metadata = HashMap::from([("model_type".to_owned(), "gpt".to_owned())]);
    write_safetensors(output, weights, Some(metadata))
}

struct ConvertedSovits {
    requires_sv: bool,
    flow_matching: bool,
}

fn convert_sovits(input: &Path, output: &Path, options: &SovitsOptions) -> Result<ConvertedSovits> {
    let prepared = PreparedCheckpoint::open(input)?;
    let mut tensors = read_state_dict(prepared.path(), &["weight", "state_dict", ""])?;
    #[cfg(not(target_arch = "wasm32"))]
    let variant = flow_matching::bundle(input, prepared.header, &mut tensors, options)?;
    #[cfg(target_arch = "wasm32")]
    let variant = None::<gpt_sovits_rs::config::FlowVariant>;
    find_tensor(&tensors, "enc_p.text_embedding.weight")?;
    let version = variant
        .map(|v| v.name())
        .unwrap_or_else(|| sovits_version(prepared.header, &tensors));
    let metadata = HashMap::from([
        ("model_type".to_owned(), "sovits".to_owned()),
        ("model_version".to_owned(), version.to_owned()),
    ]);
    let info = ConvertedSovits {
        requires_sv: tensors.iter().any(|(key, _)| key == "sv_emb.weight"),
        flow_matching: variant.is_some(),
    };
    write_safetensors(output, tensors, Some(metadata))?;
    Ok(info)
}

fn convert_sv_embedding(input: &Path, output: &Path) -> Result<()> {
    let prepared = PreparedCheckpoint::open(input)?;
    let tensor = match read_state_dict(prepared.path(), &["", "weight", "state_dict"]) {
        Ok(mut tensors) if tensors.len() == 1 => tensors.pop().expect("checked len").1,
        Ok(tensors) => bail!(
            "SV embedding checkpoint must contain exactly one tensor, found {}",
            tensors.len()
        ),
        Err(_) => read_bare_sv_tensor(prepared.path())?,
    };
    let tensor = tensor.to_dtype(DType::F32)?;
    let dims = tensor.dims();
    let tensor = match dims {
        [20480] => tensor.unsqueeze(0)?,
        [1, 20480] => tensor,
        other => bail!("SV embedding must have shape [20480] or [1, 20480], got {other:?}"),
    };
    let mut metadata = HashMap::new();
    metadata.insert("model_type".to_string(), "sv_embedding".to_string());
    metadata.insert("shape".to_string(), "1,20480".to_string());
    write_safetensors(
        output,
        vec![("sv_embedding".to_string(), tensor)],
        Some(metadata),
    )
}

fn convert_sv_model(input: &Path, output: &Path) -> Result<()> {
    let prepared = PreparedCheckpoint::open(input)?;
    let raw = read_state_dict(prepared.path(), &["", "state_dict", "model"])?;
    let tensors: Vec<(String, Tensor)> = raw
        .into_iter()
        .filter(|(name, _)| {
            !name.ends_with(".num_batches_tracked")
                && !name.starts_with("seg_1.")
                && !name.starts_with("seg_bn_1.")
                && !name.starts_with("seg_2.")
                && !name.starts_with("pool.")
        })
        .collect();

    for required in [
        "conv1.weight",
        "bn1.running_var",
        "layer1.2.conv3.weight",
        "layer2.3.conv3.weight",
        "layer3.5.fuse_models.2.local_att.4.weight",
        "layer4.2.conv3.weight",
        "layer3_ds.weight",
        "fuse34.local_att.4.weight",
    ] {
        if !tensors.iter().any(|(name, _)| name == required) {
            bail!("ERes2NetV2 SV checkpoint is missing required tensor {required}");
        }
    }

    let mut metadata = HashMap::new();
    metadata.insert("model_type".to_string(), "sv_model".to_string());
    metadata.insert(
        "architecture".to_string(),
        "eres2netv2_w24s4ep4_forward3".to_string(),
    );
    write_safetensors(output, tensors, Some(metadata))
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_sv_embedding(sv_model: &Path, audio: &Path, output: &Path) -> Result<()> {
    if matches!(
        sv_model.extension().and_then(|ext| ext.to_str()),
        Some("ckpt" | "pth" | "pt")
    ) {
        bail!(
            "{} looks like a raw PyTorch checkpoint; convert it first with `gpt-sovits-convert sv-model <ckpt> sv.safetensors`",
            sv_model.display()
        );
    }
    let sv_path = sv_model
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("SV model path is not valid UTF-8"))?;
    let extractor = gpt_sovits_rs::models::SvModel::load_with_device(sv_path, &Device::Cpu)
        .map_err(|e| anyhow::anyhow!("failed to load SV model {}: {e}", sv_model.display()))?;
    let tensor = extractor
        .extract(audio)
        .map_err(|e| {
            anyhow::anyhow!(
                "failed to extract SV embedding from {}: {e}",
                audio.display()
            )
        })?
        .to_dtype(DType::F32)?;
    let mut metadata = HashMap::new();
    metadata.insert("model_type".to_string(), "sv_embedding".to_string());
    metadata.insert("shape".to_string(), "1,20480".to_string());
    write_safetensors(
        output,
        vec![("sv_embedding".to_string(), tensor)],
        Some(metadata),
    )
}

fn convert_bert(input: &Path, output: &Path) -> Result<()> {
    let prepared = PreparedCheckpoint::open(input)?;
    let raw = read_state_dict(prepared.path(), &["", "state_dict", "model"])?;
    let mut tensors = Vec::new();
    for (name, tensor) in raw {
        if name == "bert.embeddings.position_ids" {
            continue;
        }
        if let Some(rest) = name.strip_prefix("bert.embeddings.") {
            tensors.push((format!("embeddings.{rest}"), tensor));
            continue;
        }
        if let Some(rest) = name.strip_prefix("bert.encoder.layer.") {
            let layer = rest
                .split('.')
                .next()
                .and_then(|part| part.parse::<usize>().ok());
            if layer.is_some_and(|layer| layer < 22) {
                tensors.push((format!("encoder.layer.{rest}"), tensor));
            }
        }
    }
    let required = "encoder.layer.21.output.LayerNorm.bias";
    if !tensors.iter().any(|(name, _)| name == required) {
        bail!("BERT checkpoint is missing {required}");
    }
    let mut metadata = HashMap::new();
    metadata.insert("model_type".to_string(), "bert".to_string());
    write_safetensors(output, tensors, Some(metadata))
}

fn convert_hubert(input: &Path, output: &Path) -> Result<()> {
    let prepared = PreparedCheckpoint::open(input)?;
    let raw = read_state_dict(prepared.path(), &["", "state_dict", "model"])?;
    let weight_g = find_tensor(&raw, "encoder.pos_conv_embed.conv.weight_g")?;
    let weight_v = find_tensor(&raw, "encoder.pos_conv_embed.conv.weight_v")?;
    let pos_conv_weight = normalize_weight_norm(weight_g, weight_v)?;

    let mut tensors = raw
        .into_iter()
        .filter(|(name, _)| {
            name != "masked_spec_embed" && !name.starts_with("encoder.pos_conv_embed.conv.weight_")
        })
        .collect::<Vec<_>>();
    tensors.push((
        "encoder.pos_conv_embed.conv.weight".to_string(),
        pos_conv_weight,
    ));

    let required = "encoder.layers.11.final_layer_norm.bias";
    if !tensors.iter().any(|(name, _)| name == required) {
        bail!("HuBERT checkpoint is missing {required}");
    }
    let mut metadata = HashMap::new();
    metadata.insert("model_type".to_string(), "hubert".to_string());
    write_safetensors(output, tensors, Some(metadata))
}

fn find_tensor<'a>(tensors: &'a [(String, Tensor)], name: &str) -> Result<&'a Tensor> {
    tensors
        .iter()
        .find(|(tensor_name, _)| tensor_name == name)
        .map(|(_, tensor)| tensor)
        .ok_or_else(|| anyhow::anyhow!("checkpoint is missing {name}"))
}

fn normalize_weight_norm(weight_g: &Tensor, weight_v: &Tensor) -> Result<Tensor> {
    let weight_g = weight_g.to_dtype(DType::F32)?;
    let weight_v = weight_v.to_dtype(DType::F32)?;
    let norm = weight_v
        .sqr()?
        .sum_keepdim(0)?
        .sum_keepdim(1)?
        .sqrt()?
        .clamp(1e-12f32, f32::INFINITY)?;
    Ok(weight_v.broadcast_div(&norm)?.broadcast_mul(&weight_g)?)
}

fn read_bare_sv_tensor(path: &Path) -> Result<Tensor> {
    let file = fs::File::open(path)?;
    let reader = std::io::BufReader::new(file);
    let mut zip = zip::ZipArchive::new(reader)?;
    let names: Vec<String> = zip
        .file_names()
        .map(|name| name.map(|name| name.into_owned()))
        .collect::<std::result::Result<_, _>>()?;
    let data_names: Vec<_> = names
        .iter()
        .filter(|name| {
            name.rsplit_once('/')
                .is_some_and(|(_, file)| file == "0" && name.contains("/data/"))
        })
        .cloned()
        .collect();
    if data_names.len() != 1 {
        bail!(
            "bare SV .pt must contain exactly one data/0 tensor storage, found {}",
            data_names.len()
        );
    }
    let data_name = &data_names[0];
    let size = zip.by_name(data_name)?.size() as usize;
    let dtype = match size {
        40960 => DType::F16,
        81920 => DType::F32,
        _ => bail!("bare SV tensor storage has unexpected byte length {size}"),
    };
    let mut reader = zip.by_name(data_name)?;
    let mut bytes = Vec::with_capacity(size);
    reader.read_to_end(&mut bytes)?;
    match dtype {
        DType::F16 => {
            let values = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half::f16::from_bits(u16::from_le_bytes(*chunk)))
                .collect::<Vec<_>>();
            Ok(Tensor::from_vec(values, (1, 20480), &Device::Cpu)?)
        }
        DType::F32 => {
            let values = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect::<Vec<_>>();
            Ok(Tensor::from_vec(values, (1, 20480), &Device::Cpu)?)
        }
        _ => unreachable!("only f16/f32 are matched above"),
    }
}

fn read_state_dict(path: &Path, keys: &[&str]) -> Result<Vec<(String, Tensor)>> {
    let mut last_error = None;
    for key in keys {
        let key = if key.is_empty() { None } else { Some(*key) };
        match read_state_dict_with_key(path, key) {
            Ok(tensors) if !tensors.is_empty() => return Ok(tensors),
            Ok(_) => {
                last_error = Some(format!("no tensors found with key {key:?}"));
            }
            Err(err) => {
                last_error = Some(err.to_string());
            }
        }
    }
    bail!(
        "failed to read tensors from {}: {}",
        path.display(),
        last_error.unwrap_or_else(|| "no compatible state_dict found".to_string())
    )
}

fn read_state_dict_with_key(path: &Path, key: Option<&str>) -> Result<Vec<(String, Tensor)>> {
    let pth = PthTensors::new(path, key)?;
    let mut names: Vec<_> = pth.tensor_infos().keys().cloned().collect();
    names.sort();
    let mut tensors = Vec::with_capacity(names.len());
    for name in names {
        if let Some(tensor) = pth.get(&name)? {
            tensors.push((name, tensor.to_dtype(DType::F32)?));
        }
    }
    Ok(tensors)
}

fn write_safetensors(
    output: &Path,
    tensors: Vec<(String, Tensor)>,
    metadata: Option<HashMap<String, String>>,
) -> Result<()> {
    if tensors.is_empty() {
        bail!("no tensors to write");
    }
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = output.with_extension(format!(
        "{}.tmp",
        output
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("safetensors")
    ));
    let count = tensors.len();
    serialize_to_file(tensors, metadata, &temporary)?;
    fs::rename(&temporary, output)?;
    let size_mb = output.metadata()?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "Saved {} tensors to {} ({size_mb:.1} MiB)",
        count,
        output.display()
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut file = fs::File::open(path).with_context(|| format!("Open {}", path.display()))?;
    let mut sha = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        sha.update(&buffer[..count]);
    }
    let actual: String = sha
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(actual)
}

fn sovits_version(header: [u8; 2], tensors: &[(String, Tensor)]) -> &'static str {
    match &header {
        b"00" => return "v1",
        b"01" => return "v2",
        b"05" => return "v2Pro",
        b"06" => return "v2ProPlus",
        _ => {}
    }
    if tensors.iter().any(|(name, _)| name == "ge_to512.weight")
        && tensors.iter().any(|(name, _)| name == "sv_emb.weight")
    {
        // Official ProPlus archives have a standard ZIP header, unlike trained exports.
        if tensors
            .iter()
            .any(|(name, t)| name == "dec.conv_pre.weight" && t.dims().first() == Some(&768))
        {
            return "v2ProPlus";
        }
        return "v2Pro";
    }
    if tensors
        .iter()
        .find(|(name, _)| name == "enc_p.text_embedding.weight")
        .is_some_and(|(_, tensor)| tensor.dims().first() == Some(&322))
    {
        return "v1";
    }
    "v2"
}

struct PreparedCheckpoint {
    header: [u8; 2],
    path: PathBuf,
    temporary: Option<PathBuf>,
}

impl PreparedCheckpoint {
    fn open(input: &Path) -> Result<Self> {
        let mut header = [0; 2];
        fs::File::open(input)
            .and_then(|mut f| f.read_exact(&mut header))
            .with_context(|| format!("failed to read {}", input.display()))?;
        if !matches!(
            &header,
            b"00" | b"01" | b"02" | b"03" | b"04" | b"05" | b"06" | b"07" | b"08"
        ) {
            return Ok(Self {
                header,
                path: input.to_path_buf(),
                temporary: None,
            });
        }
        let mut patched = fs::read(input)?;
        patched[0] = b'P';
        patched[1] = b'K';
        let temporary = std::env::temp_dir().join(format!(
            "gpt-sovits-convert-{}-{}.pth",
            std::process::id(),
            input
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("checkpoint")
        ));
        fs::write(&temporary, patched)
            .with_context(|| format!("failed to write temporary {}", temporary.display()))?;
        Ok(Self {
            header,
            path: temporary.clone(),
            temporary: Some(temporary),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for PreparedCheckpoint {
    fn drop(&mut self) {
        if let Some(path) = self.temporary.as_ref() {
            let _ = fs::remove_file(path);
        }
    }
}
