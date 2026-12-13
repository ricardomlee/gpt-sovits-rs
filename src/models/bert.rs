//! BERT feature extractor — pure candle (chinese-roberta-wwm-ext-large).
//!
//! `BertModel` provides shared ownership and tokenizer discovery;
//! `BertCandleModel` runs a self-contained BF16/F16/F32-safe RoBERTa/BERT encoder
//! and streams safetensors weights into the target dtype before uploading to GPU.

use crate::Result;
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, LayerNorm, Linear, VarBuilder, embedding, layer_norm, linear};
use std::{collections::HashMap, sync::Arc};
use tokenizers::Tokenizer;

pub const DTYPE_F32: DType = DType::F32;
pub const DTYPE_BF16: DType = DType::BF16;

fn device_str(dev: &Device) -> &'static str {
    match dev {
        Device::Cpu => "cpu",
        Device::Cuda(_) => "cuda",
        Device::Metal(_) => "mps",
    }
}

#[derive(Clone)]
pub struct BertModel {
    model: Arc<BertCandleModel>,
    device: &'static str,
}

impl BertModel {
    pub fn load(path: &str) -> Result<Self> {
        Self::load_with_device(path, &Device::Cpu)
    }

    /// Load from safetensors path. Tokenizer is looked up as `{dir}/tokenizer.json`
    /// or `models/bert/tokenizer.json` as fallback.
    pub fn load_with_device(path: &str, device: &Device) -> Result<Self> {
        Self::load_with_dtype(path, device, DType::F32)
    }

    pub fn load_bf16(path: &str, device: &Device) -> Result<Self> {
        Self::load_with_dtype(path, device, DType::BF16)
    }

    fn load_with_dtype(path: &str, device: &Device, dtype: DType) -> Result<Self> {
        let weights_path = std::path::Path::new(path);
        let tokenizer_path = weights_path.with_file_name("tokenizer.json");
        let tokenizer_path = if tokenizer_path.exists() {
            tokenizer_path
        } else {
            std::path::PathBuf::from("models/bert/tokenizer.json")
        };
        let model = BertCandleModel::load_with_dtype(weights_path, &tokenizer_path, device, dtype)?;
        Ok(Self {
            model: Arc::new(model),
            device: device_str(device),
        })
    }

    pub fn extract(&mut self, text: &str) -> Result<Tensor> {
        self.model.extract(text)
    }

    pub fn device(&self) -> &str {
        self.device
    }

    pub fn dtype(&self) -> DType {
        self.model.dtype()
    }
}

impl crate::models::Model for BertModel {
    fn load(path: &str) -> Result<Self> {
        Self::load(path)
    }

    fn device(&self) -> &str {
        self.device
    }
}

/// Exported BERT-large configuration, using the third-from-last hidden state.
#[derive(Debug, Clone, Copy)]
struct BertConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    layer_norm_eps: f64,
}

fn chinese_roberta_large_config() -> BertConfig {
    BertConfig {
        vocab_size: 21128,
        hidden_size: 1024,
        num_hidden_layers: 22,
        num_attention_heads: 16,
        intermediate_size: 4096,
        max_position_embeddings: 512,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
    }
}

struct BertEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: LayerNorm,
}

impl BertEmbeddings {
    fn load(vb: VarBuilder, config: &BertConfig) -> candle_core::Result<Self> {
        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("word_embeddings"),
        )?;
        let position_embeddings = embedding(
            config.max_position_embeddings,
            config.hidden_size,
            vb.pp("position_embeddings"),
        )?;
        let token_type_embeddings = embedding(
            config.type_vocab_size,
            config.hidden_size,
            vb.pp("token_type_embeddings"),
        )?;
        let layer_norm = layer_norm(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("LayerNorm"),
        )?;
        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            layer_norm,
        })
    }

    fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> candle_core::Result<Tensor> {
        let (_batch, seq_len) = input_ids.dims2()?;
        let input_embeddings = self.word_embeddings.forward(input_ids)?;
        let token_type_embeddings = self.token_type_embeddings.forward(token_type_ids)?;
        let mut embeddings = (&input_embeddings + token_type_embeddings)?;
        let position_ids: Vec<u32> = (0..seq_len as u32).collect();
        let position_ids = Tensor::new(&position_ids[..], input_ids.device())?;
        embeddings = embeddings.broadcast_add(&self.position_embeddings.forward(&position_ids)?)?;
        self.layer_norm.forward(&embeddings)
    }
}

struct BertSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
    inv_sqrt_head_size: f64,
}

impl BertSelfAttention {
    fn load(vb: VarBuilder, config: &BertConfig) -> candle_core::Result<Self> {
        let attention_head_size = config.hidden_size / config.num_attention_heads;
        let all_head_size = config.num_attention_heads * attention_head_size;
        let query = linear(config.hidden_size, all_head_size, vb.pp("query"))?;
        let key = linear(config.hidden_size, all_head_size, vb.pp("key"))?;
        let value = linear(config.hidden_size, all_head_size, vb.pp("value"))?;
        Ok(Self {
            query,
            key,
            value,
            num_attention_heads: config.num_attention_heads,
            attention_head_size,
            inv_sqrt_head_size: (attention_head_size as f64).sqrt(),
        })
    }

    fn transpose_for_scores(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let mut shape = xs.dims().to_vec();
        shape.pop();
        shape.push(self.num_attention_heads);
        shape.push(self.attention_head_size);
        xs.reshape(shape.as_slice())?.transpose(1, 2)?.contiguous()
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        pad_mask_4d: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let query_layer = self.transpose_for_scores(&self.query.forward(hidden_states)?)?;
        let key_layer = self.transpose_for_scores(&self.key.forward(hidden_states)?)?;
        let value_layer = self.transpose_for_scores(&self.value.forward(hidden_states)?)?;

        let mut attention_scores =
            (query_layer.matmul(&key_layer.t()?)? / self.inv_sqrt_head_size)?;
        if let Some(pad_mask) = pad_mask_4d {
            attention_scores = mask_padded_attention_scores(&attention_scores, pad_mask)?;
        }
        let attention_probs = candle_nn::ops::softmax_last_dim(&attention_scores)?;
        let context_layer = attention_probs
            .matmul(&value_layer)?
            .transpose(1, 2)?
            .contiguous()?;
        context_layer.flatten_from(candle_core::D::Minus2)
    }
}

/// Replace padded positions (`pad_mask != 0`) with a finite negative fill value for `dtype`.
///
/// Unlike `candle_transformers::models::bert::get_extended_attention_mask`, this never casts
/// `f32::MIN` to BF16/F16 (which rounds to `-inf` and turns valid positions into `0 * -inf = NaN`).
fn mask_padded_attention_scores(
    attention_scores: &Tensor,
    pad_mask_4d: &Tensor,
) -> candle_core::Result<Tensor> {
    let dtype = attention_scores.dtype();
    let neg_fill_f32: f32 = match dtype {
        DType::F16 => -65_504.0,
        _ => -1.0e9,
    };
    let fill = Tensor::new(neg_fill_f32, attention_scores.device())?
        .to_dtype(dtype)?
        .broadcast_as(attention_scores.shape())?;
    let pad_mask = pad_mask_4d.broadcast_as(attention_scores.shape())?;
    pad_mask.where_cond(&fill, attention_scores)
}

struct BertLayer {
    attention: BertSelfAttention,
    attention_dense: Linear,
    attention_norm: LayerNorm,
    intermediate_dense: Linear,
    output_dense: Linear,
    output_norm: LayerNorm,
}

impl BertLayer {
    fn load(vb: VarBuilder, config: &BertConfig) -> candle_core::Result<Self> {
        let attn_vb = vb.pp("attention");
        let attention = BertSelfAttention::load(attn_vb.pp("self"), config)?;
        let attn_out_vb = attn_vb.pp("output");
        let attention_dense = linear(
            config.hidden_size,
            config.hidden_size,
            attn_out_vb.pp("dense"),
        )?;
        let attention_norm = layer_norm(
            config.hidden_size,
            config.layer_norm_eps,
            attn_out_vb.pp("LayerNorm"),
        )?;
        let intermediate_dense = linear(
            config.hidden_size,
            config.intermediate_size,
            vb.pp("intermediate").pp("dense"),
        )?;
        let out_vb = vb.pp("output");
        let output_dense = linear(
            config.intermediate_size,
            config.hidden_size,
            out_vb.pp("dense"),
        )?;
        let output_norm = layer_norm(
            config.hidden_size,
            config.layer_norm_eps,
            out_vb.pp("LayerNorm"),
        )?;
        Ok(Self {
            attention,
            attention_dense,
            attention_norm,
            intermediate_dense,
            output_dense,
            output_norm,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        pad_mask_4d: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let self_output = self.attention.forward(hidden_states, pad_mask_4d)?;
        let attention_output = self
            .attention_norm
            .forward(&(self.attention_dense.forward(&self_output)? + hidden_states)?)?;
        let intermediate = self
            .intermediate_dense
            .forward(&attention_output)?
            .gelu_erf()?;
        self.output_norm
            .forward(&(self.output_dense.forward(&intermediate)? + &attention_output)?)
    }
}

struct BertEncoderModel {
    embeddings: BertEmbeddings,
    layers: Vec<BertLayer>,
}

impl BertEncoderModel {
    fn load(vb: VarBuilder, config: &BertConfig) -> candle_core::Result<Self> {
        let root_vb = if vb.contains_tensor("bert.embeddings.word_embeddings.weight") {
            vb.pp("bert")
        } else {
            vb
        };
        let embeddings = BertEmbeddings::load(root_vb.pp("embeddings"), config)?;
        let enc_vb = root_vb.pp("encoder");
        let layers = (0..config.num_hidden_layers)
            .map(|idx| BertLayer::load(enc_vb.pp(format!("layer.{idx}")), config))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Self { embeddings, layers })
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        token_type_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let mut hidden_states = self.embeddings.forward(input_ids, token_type_ids)?;
        let pad_mask_4d = match attention_mask {
            Some(mask) => {
                let mask_4d = match mask.rank() {
                    2 => mask.unsqueeze(1)?.unsqueeze(1)?,
                    3 => mask.unsqueeze(1)?,
                    _ => candle_core::bail!("Wrong shape for attention_mask: {:?}", mask.dims()),
                };
                Some(mask_4d.eq(0u32)?)
            }
            None => None,
        };
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, pad_mask_4d.as_ref())?;
        }
        Ok(hidden_states)
    }
}

pub struct BertCandleModel {
    model: BertEncoderModel,
    tokenizer: Tokenizer,
    device: Device,
    dtype: DType,
    max_length: usize,
    vocab_size: usize,
}

fn validate_token_ids(ids: &[u32], max_length: usize, vocab_size: usize) -> Result<()> {
    if ids.len() > max_length {
        return Err(crate::Error::InferenceError(format!(
            "BERT input has {} tokens; maximum is {max_length}; split the text into shorter chunks",
            ids.len()
        )));
    }
    if let Some(id) = ids.iter().find(|id| **id as usize >= vocab_size) {
        return Err(crate::Error::InferenceError(format!(
            "BERT token ID {id} is outside vocabulary size {vocab_size}; check tokenizer.json"
        )));
    }
    Ok(())
}

/// Stream safetensors weights from disk, converting each tensor to `dtype` on host before
/// transferring to `device` so BF16 CUDA loads never spike GPU memory with F32 intermediates.
#[cfg(not(target_arch = "wasm32"))]
fn load_bert_weights_streaming(
    weights_path: &std::path::Path,
    device: &Device,
    dtype: DType,
) -> Result<HashMap<String, Tensor>> {
    // SAFETY: Checkpoints are immutable while loading; views are copied into owned tensors.
    let mapped = unsafe { candle_core::safetensors::MmapedSafetensors::new(weights_path) }
        .map_err(|e| {
            crate::Error::ModelLoadError(format!("Failed to map BERT safetensors: {e}"))
        })?;
    let mut weights = HashMap::new();
    for (name, view) in mapped.tensors() {
        let src_dtype = match view.dtype() {
            safetensors::tensor::Dtype::F32 => DType::F32,
            safetensors::tensor::Dtype::F16 => DType::F16,
            safetensors::tensor::Dtype::BF16 => DType::BF16,
            safetensors::tensor::Dtype::I64 => DType::I64,
            other => {
                return Err(crate::Error::ModelLoadError(format!(
                    "Unsupported BERT tensor dtype {other:?} for {name}"
                )));
            }
        };
        let tensor = if src_dtype == dtype {
            Tensor::from_raw_buffer(view.data(), src_dtype, view.shape(), device)
        } else {
            Tensor::from_raw_buffer(view.data(), src_dtype, view.shape(), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(device)
        }
        .map_err(|e| {
            crate::Error::ModelLoadError(format!("Failed to load BERT tensor {name}: {e}"))
        })?;
        weights.insert(name, tensor);
    }
    Ok(weights)
}

impl BertCandleModel {
    pub fn load(
        weights_path: &std::path::Path,
        tokenizer_path: &std::path::Path,
        device: &Device,
    ) -> Result<Self> {
        Self::load_with_dtype(weights_path, tokenizer_path, device, DType::F32)
    }

    pub fn load_bf16(
        weights_path: &std::path::Path,
        tokenizer_path: &std::path::Path,
        device: &Device,
    ) -> Result<Self> {
        Self::load_with_dtype(weights_path, tokenizer_path, device, DType::BF16)
    }

    pub fn load_with_dtype(
        weights_path: &std::path::Path,
        tokenizer_path: &std::path::Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        let weights = load_bert_weights_streaming(weights_path, device, dtype)?;
        #[cfg(target_arch = "wasm32")]
        let weights = candle_core::safetensors::load(weights_path, device)?;
        Self::from_weights(weights, device, dtype, || {
            Tokenizer::from_file(tokenizer_path)
        })
    }

    /// Construct a CPU model from decoded tensors and a tokenizer JSON buffer.
    pub fn from_cpu_weights(weights: HashMap<String, Tensor>, tokenizer: &[u8]) -> Result<Self> {
        Self::from_weights(weights, &Device::Cpu, DType::F32, || {
            Tokenizer::from_bytes(tokenizer)
        })
    }

    fn from_weights(
        weights: HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
        tokenizer: impl FnOnce() -> tokenizers::Result<Tokenizer>,
    ) -> Result<Self> {
        // Converted checkpoints use lowercase layer_norm; normalize to LayerNorm.
        let weights = weights
            .into_iter()
            .map(|(k, v)| (k.replace("layer_norm", "LayerNorm"), v))
            .collect();

        let vb = VarBuilder::from_tensors(weights, dtype, device);
        let config = chinese_roberta_large_config();
        let model = BertEncoderModel::load(vb, &config)?;

        let tokenizer =
            tokenizer().map_err(|e| crate::Error::ModelLoadError(format!("tokenizer: {e}")))?;

        Ok(Self {
            model,
            tokenizer,
            device: device.clone(),
            dtype,
            max_length: config.max_position_embeddings,
            vocab_size: config.vocab_size,
        })
    }

    /// Returns `[1, seq_len, 1024]` in F32 (caller always expects F32).
    pub fn extract(&self, text: &str) -> Result<Tensor> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| crate::Error::InferenceError(format!("tokenize: {e}")))?;

        let ids: Vec<u32> = enc.get_ids().to_vec();
        // Validate on the host: CUDA index errors can poison subsequent requests.
        validate_token_ids(&ids, self.max_length, self.vocab_size)?;
        let mask: Vec<u32> = enc.get_attention_mask().to_vec();
        let seq = ids.len();

        let input_ids = Tensor::from_vec(ids, (1, seq), &self.device)?;
        let token_type_ids = Tensor::zeros((1, seq), DType::U32, &self.device)?;
        // Single-utterance inputs have no padding; skip mask construction when all tokens are active.
        let attn_mask = if mask.iter().all(|&m| m != 0) {
            None
        } else {
            Some(Tensor::from_vec(mask, (1, seq), &self.device)?)
        };

        let out = self
            .model
            .forward(&input_ids, &token_type_ids, attn_mask.as_ref())?;

        if self.dtype != DType::F32 {
            Ok(out.to_dtype(DType::F32)?)
        } else {
            Ok(out)
        }
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_transformers::models::bert::{
        BertModel as CandleBertModel, Config as CandleBertConfig, HiddenAct, PositionEmbeddingType,
    };

    fn synthetic_weights(config: &BertConfig, dtype: DType) -> HashMap<String, Tensor> {
        let dev = &Device::Cpu;
        let mut seed: u64 = 0x5EED_BEEF_1234_5678;
        let mut next_f32 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            u * 0.15
        };
        let mut make = |shape: &[usize]| -> Tensor {
            let count: usize = shape.iter().product();
            let vals: Vec<f32> = (0..count).map(|_| next_f32()).collect();
            Tensor::from_vec(vals, shape, dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let ones = |n: usize| -> Tensor { Tensor::ones(n, dtype, dev).unwrap() };
        let zeros = |n: usize| -> Tensor { Tensor::zeros(n, dtype, dev).unwrap() };

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let mut map = HashMap::new();
        map.insert(
            "embeddings.word_embeddings.weight".into(),
            make(&[config.vocab_size, h]),
        );
        map.insert(
            "embeddings.position_embeddings.weight".into(),
            make(&[config.max_position_embeddings, h]),
        );
        map.insert(
            "embeddings.token_type_embeddings.weight".into(),
            make(&[config.type_vocab_size, h]),
        );
        map.insert("embeddings.LayerNorm.weight".into(), ones(h));
        map.insert("embeddings.LayerNorm.bias".into(), zeros(h));

        for i in 0..config.num_hidden_layers {
            let p = format!("encoder.layer.{i}");
            for proj in ["query", "key", "value"] {
                map.insert(format!("{p}.attention.self.{proj}.weight"), make(&[h, h]));
                map.insert(format!("{p}.attention.self.{proj}.bias"), zeros(h));
            }
            map.insert(format!("{p}.attention.output.dense.weight"), make(&[h, h]));
            map.insert(format!("{p}.attention.output.dense.bias"), zeros(h));
            map.insert(format!("{p}.attention.output.LayerNorm.weight"), ones(h));
            map.insert(format!("{p}.attention.output.LayerNorm.bias"), zeros(h));
            map.insert(format!("{p}.intermediate.dense.weight"), make(&[inter, h]));
            map.insert(format!("{p}.intermediate.dense.bias"), zeros(inter));
            map.insert(format!("{p}.output.dense.weight"), make(&[h, inter]));
            map.insert(format!("{p}.output.dense.bias"), zeros(h));
            map.insert(format!("{p}.output.LayerNorm.weight"), ones(h));
            map.insert(format!("{p}.output.LayerNorm.bias"), zeros(h));
        }
        map
    }

    fn tiny_config() -> BertConfig {
        BertConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 32,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
        }
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn compatibility_exports_preserve_the_bert_api() {
        let _: fn(&str) -> Result<crate::models::BertModel> = BertModel::load;
        let _: fn(
            &std::path::Path,
            &std::path::Path,
            &Device,
        ) -> Result<crate::models::BertCandleModel> =
            crate::models::bert_candle::BertCandleModel::load;
        assert_eq!(crate::models::bert_candle::DTYPE_F32, DTYPE_F32);
        assert_eq!(crate::models::bert_candle::DTYPE_BF16, DTYPE_BF16);
    }

    #[test]
    fn validates_position_and_vocabulary_bounds_before_gpu_indexing() {
        assert!(validate_token_ids(&vec![21127; 512], 512, 21128).is_ok());
        let long = validate_token_ids(&vec![0; 513], 512, 21128).unwrap_err();
        assert!(long.to_string().contains("513 tokens; maximum is 512"));
        let invalid = validate_token_ids(&[101, 21128, 102], 512, 21128).unwrap_err();
        assert!(invalid.to_string().contains("outside vocabulary"));
    }

    #[test]
    fn f32_encoder_matches_candle_transformers_reference() {
        let cfg = tiny_config();
        let weights = synthetic_weights(&cfg, DType::F32);
        let ours = BertEncoderModel::load(
            VarBuilder::from_tensors(weights.clone(), DType::F32, &Device::Cpu),
            &cfg,
        )
        .unwrap();
        let ref_cfg = CandleBertConfig {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            intermediate_size: cfg.intermediate_size,
            hidden_act: HiddenAct::Gelu,
            hidden_dropout_prob: 0.0,
            max_position_embeddings: cfg.max_position_embeddings,
            type_vocab_size: cfg.type_vocab_size,
            initializer_range: 0.02,
            layer_norm_eps: cfg.layer_norm_eps,
            pad_token_id: 0,
            position_embedding_type: PositionEmbeddingType::Absolute,
            use_cache: false,
            classifier_dropout: None,
            model_type: Some("bert".to_string()),
        };
        let reference = CandleBertModel::load(
            VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu),
            &ref_cfg,
        )
        .unwrap();

        let input_ids = Tensor::new(&[[1u32, 7, 19, 42, 0, 0]], &Device::Cpu).unwrap();
        let token_type_ids = Tensor::zeros((1, 6), DType::U32, &Device::Cpu).unwrap();

        // 1. Unpadded (all active tokens)
        let ref_unpadded = reference
            .forward(&input_ids, &token_type_ids, None)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let our_unpadded = ours
            .forward(&input_ids, &token_type_ids, None)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_diff_unpadded = ref_unpadded
            .iter()
            .zip(&our_unpadded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_unpadded < 1e-5,
            "F32 unpadded mismatch vs candle-transformers: {max_diff_unpadded}"
        );

        // 2. Padded (trailing zeros masked out)
        let mask = Tensor::new(&[[1u32, 1, 1, 1, 0, 0]], &Device::Cpu).unwrap();
        let ref_padded = reference
            .forward(&input_ids, &token_type_ids, Some(&mask))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let our_padded = ours
            .forward(&input_ids, &token_type_ids, Some(&mask))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_diff_padded = ref_padded
            .iter()
            .zip(&our_padded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_padded < 1e-5,
            "F32 padded mismatch vs candle-transformers: {max_diff_padded}"
        );
    }

    #[test]
    fn bf16_and_f16_encoders_are_finite_and_close_to_f32_with_and_without_padding() {
        let cfg = tiny_config();
        let weights_f32 = synthetic_weights(&cfg, DType::F32);
        let f32_model = BertEncoderModel::load(
            VarBuilder::from_tensors(weights_f32.clone(), DType::F32, &Device::Cpu),
            &cfg,
        )
        .unwrap();

        let input_ids = Tensor::new(&[[1u32, 5, 13, 29, 0, 0]], &Device::Cpu).unwrap();
        let token_type_ids = Tensor::zeros((1, 6), DType::U32, &Device::Cpu).unwrap();
        let pad_mask = Tensor::new(&[[1u32, 1, 1, 1, 0, 0]], &Device::Cpu).unwrap();

        let f32_unpadded = f32_model
            .forward(&input_ids, &token_type_ids, None)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let f32_padded = f32_model
            .forward(&input_ids, &token_type_ids, Some(&pad_mask))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for dtype in [DType::BF16, DType::F16] {
            let weights_low = synthetic_weights(&cfg, dtype);
            let low_model = BertEncoderModel::load(
                VarBuilder::from_tensors(weights_low, dtype, &Device::Cpu),
                &cfg,
            )
            .unwrap();

            for (label, mask_opt, expected) in [
                ("unpadded", None, &f32_unpadded),
                ("padded", Some(&pad_mask), &f32_padded),
            ] {
                let actual = low_model
                    .forward(&input_ids, &token_type_ids, mask_opt)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert!(
                    actual.iter().all(|v| v.is_finite()),
                    "{dtype:?} {label} produced non-finite values"
                );
                let cos = cosine_similarity(expected, &actual);
                assert!(
                    cos > 0.999,
                    "{dtype:?} {label} cosine similarity too low: {cos}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires local models/bert/bert.safetensors via GPT_SOVITS_BERT_MODEL"]
    fn real_bert_bf16_matches_f32_closely() {
        let path = std::env::var("GPT_SOVITS_BERT_MODEL")
            .unwrap_or_else(|_| "models/bert/bert.safetensors".into());
        let mut f32_bert = BertModel::load_with_device(&path, &Device::Cpu).unwrap();
        let mut bf16_bert = BertModel::load_bf16(&path, &Device::Cpu).unwrap();
        assert_eq!(f32_bert.dtype(), DType::F32);
        assert_eq!(bf16_bert.dtype(), DType::BF16);

        for sample in [
            "面包刚出炉，坐下来一起吃早餐吧。",
            "雨停了，河边的路灯亮了。我们慢慢走回家吧。",
            "请把音量调到百分之五十，十分钟后再提醒我。",
        ] {
            let a = f32_bert
                .extract(sample)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = bf16_bert
                .extract(sample)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(a.len(), b.len());
            assert!(b.iter().all(|v| v.is_finite()));
            let cos = cosine_similarity(&a, &b);
            let max_abs = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let mean_abs =
                a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
            eprintln!(
                "BERT F32 vs BF16 [{sample}]: cos={cos:.6}, mean_abs={mean_abs:.5}, max_abs={max_abs:.5}"
            );
            assert!(cos > 0.995, "BF16 cosine similarity too low: {cos}");
        }
    }
}
