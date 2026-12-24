//! Inspect safetensors headers for diagnostics and voice selection without loading weights.
use gpt_sovits_rs::config::FlowVariant;
use std::path::Path;

#[derive(Clone, Copy, serde::Serialize)]
pub(crate) struct AcousticModel {
    pub version: &'static str,
    pub sample_rate: u32,
}

pub(crate) struct Header {
    pub count: usize,
    pub variant: Option<FlowVariant>,
    pub acoustic: Option<AcousticModel>,
}

pub(crate) fn read_header(path: &Path) -> Result<Header, String> {
    use std::io::Read;

    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes)
        .map_err(|e| e.to_string())?;
    let header_len = u64::from_le_bytes(header_len_bytes) as usize;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(format!("invalid safetensors header length: {header_len}"));
    }
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_slice(&header).map_err(|e| e.to_string())?;
    let object = value
        .as_object()
        .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;
    let variant =
        FlowVariant::detect(object.keys().map(String::as_str)).map_err(|e| e.to_string())?;
    if let Some(v) = variant
        && let Some(tag) = value["__metadata__"]["model_version"].as_str()
        && tag != v.name()
    {
        return Err("model_version does not match bundled vocoder".into());
    }
    let count = object
        .keys()
        .filter(|key| key.as_str() != "__metadata__")
        .count();
    let acoustic = if let Some(v) = variant {
        Some(AcousticModel {
            version: v.name(),
            sample_rate: v.sample_rate(),
        })
    } else if let Some(width) = value["dec.conv_pre.weight"]["shape"][0].as_u64() {
        // Older converters tagged both official Pro checkpoints as v2Pro.
        let version = if object.contains_key("sv_emb.weight") {
            if width == 768 { "v2ProPlus" } else { "v2Pro" }
        } else if value["enc_p.text_embedding.weight"]["shape"][0] == 322 {
            "v1"
        } else {
            "v2"
        };
        Some(AcousticModel {
            version,
            sample_rate: 32_000,
        })
    } else {
        None
    };
    Ok(Header {
        count,
        variant,
        acoustic,
    })
}
