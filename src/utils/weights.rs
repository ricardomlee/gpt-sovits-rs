//! Model Weights Loader
//!
//! Utilities for loading and converting model weights from safetensors format

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, D, DType, Device, Layout, Shape, Tensor};
use rayon::prelude::*;
use safetensors::{SafeTensors, tensor::Dtype};
use std::collections::HashMap;
use std::path::Path;

use crate::{Error, Result};

struct ParallelIm2Col1d {
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
}

impl CustomOp1 for ParallelIm2Col1d {
    fn name(&self) -> &'static str {
        "parallel-im2col1d"
    }

    fn cpu_fwd(
        &self,
        storage: &CpuStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let values = match storage {
            CpuStorage::F32(values) => values,
            _ => {
                return Err(candle_core::Error::UnsupportedDTypeForOp(
                    storage.dtype(),
                    self.name(),
                ));
            }
        };
        let (batch, channels, length) = layout.shape().dims3()?;
        let output_length =
            (length + 2 * self.padding - self.dilation * (self.kernel - 1) - 1) / self.stride + 1;
        let row_size = channels * self.kernel;
        let strides = layout.stride();
        let (batch_stride, channel_stride, time_stride) = (strides[0], strides[1], strides[2]);
        let start_offset = layout.start_offset();
        let mut output = vec![0f32; batch * output_length * row_size];

        output
            .par_chunks_mut(row_size)
            .enumerate()
            .for_each(|(row_index, row)| {
                let batch_index = row_index / output_length;
                let output_pos = row_index % output_length;
                let batch_offset = start_offset + batch_index * batch_stride;
                for channel in 0..channels {
                    let input_offset = batch_offset + channel * channel_stride;
                    let output_offset = channel * self.kernel;
                    for kernel_pos in 0..self.kernel {
                        let padded_pos = output_pos * self.stride + kernel_pos * self.dilation;
                        if padded_pos >= self.padding && padded_pos < length + self.padding {
                            row[output_offset + kernel_pos] =
                                values[input_offset + (padded_pos - self.padding) * time_stride];
                        }
                    }
                }
            });

        Ok((
            CpuStorage::F32(output),
            (batch, output_length, row_size).into(),
        ))
    }
}

fn conv1d_forward(
    input: &Tensor,
    weight: &Tensor,
    padding: usize,
    stride: usize,
    dilation: usize,
) -> Result<Tensor> {
    let (batch, input_channels, length) = input.dims3()?;
    let (output_channels, weight_channels, kernel) = weight.dims3()?;

    if input.device().is_cpu()
        && input.dtype() == DType::F32
        && weight.dtype() == DType::F32
        && input_channels == weight_channels
    {
        // Pointwise 1x1 conv1d is a direct [out_ch, in_ch] @ [in_ch, length] GEMM:
        // avoids Candle's Im2Col1D transpose + post-matmul transpose copies completely.
        if kernel == 1
            && padding == 0
            && stride == 1
            && dilation == 1
            && input.is_contiguous()
            && weight.is_contiguous()
        {
            if batch == 1 {
                let w2 = weight.reshape((output_channels, input_channels))?;
                let x2 = input.reshape((input_channels, length))?;
                return w2
                    .matmul(&x2)?
                    .reshape((1, output_channels, length))
                    .map_err(Into::into);
            }
            let w3 = weight.reshape((1, output_channels, input_channels))?;
            return w3.broadcast_matmul(input).map_err(Into::into);
        }

        // Parallel im2col + SIMD GEMM beats single-threaded Im2Col1D on all multi-core CPUs.
        if kernel > 1 && input.elem_count() * kernel >= 32_768 {
            let columns = input.apply_op1_no_bwd(&ParallelIm2Col1d {
                kernel,
                stride,
                dilation,
                padding,
            })?;
            let weight_t = weight
                .reshape((output_channels, input_channels * kernel))?
                .t()?
                .unsqueeze(0)?
                .broadcast_as((batch, input_channels * kernel, output_channels))?;
            let output = columns.matmul(&weight_t)?.transpose(1, 2)?.contiguous()?;
            return Ok(output);
        }
    }

    Ok(input.conv1d(weight, padding, stride, dilation, 1)?)
}

/// Load weights from a safetensors file
pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<HashMap<String, Tensor>> {
    load_safetensors_with_device(path, &Device::Cpu)
}

/// Load weights into the requested device using the checkpoint's original dtypes.
///
/// On native targets, treat checkpoint files as immutable during loading. To update
/// one while serving requests, write a new file and replace the old path atomically.
pub fn load_safetensors_with_device<P: AsRef<Path>>(
    path: P,
    device: &Device,
) -> Result<HashMap<String, Tensor>> {
    load_safetensors_on(path.as_ref(), |_| Some(device))
}

pub(crate) fn load_safetensors_on<'a>(
    path: &Path,
    placement: impl Fn(&str) -> Option<&'a Device>,
) -> Result<HashMap<String, Tensor>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        // SAFETY: Checkpoints are immutable while in use. Mapping and tensor views are
        // scoped to this call, and Candle copies their data into owned device storage.
        let mapped =
            unsafe { candle_core::safetensors::MmapedSafetensors::new(path) }.map_err(|error| {
                Error::ModelLoadError(format!("Failed to map safetensors: {error}"))
            })?;
        let mut weights = HashMap::new();
        for (name, view) in mapped.tensors() {
            let dtype = checkpoint_dtype(view.dtype())?;
            if let Some(device) = placement(&name) {
                let tensor = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), device)
                    .map_err(|error| {
                        Error::ModelLoadError(format!("Failed to create tensor {name}: {error}"))
                    })?;
                weights.insert(name, tensor);
            }
        }
        Ok(weights)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let bytes = std::fs::read(path)
            .map_err(|error| Error::ModelLoadError(format!("Failed to read file: {error}")))?;
        let mut weights = HashMap::new();
        for (name, tensor) in decode_safetensors(&bytes)? {
            if let Some(device) = placement(&name) {
                let tensor = tensor.to_device(device).map_err(|error| {
                    Error::ModelLoadError(format!("Failed to load tensor {name}: {error}"))
                })?;
                weights.insert(name, tensor);
            }
        }
        Ok(weights)
    }
}

fn checkpoint_dtype(dtype: Dtype) -> Result<DType> {
    match dtype {
        Dtype::F32 => Ok(DType::F32),
        Dtype::F16 => Ok(DType::F16),
        Dtype::BF16 => Ok(DType::BF16),
        Dtype::I64 => Ok(DType::I64),
        other => Err(Error::ModelLoadError(format!(
            "Unsupported dtype: {other:?}"
        ))),
    }
}

pub(crate) fn decode_safetensors(buffer: &[u8]) -> Result<HashMap<String, Tensor>> {
    let safetensors = SafeTensors::deserialize(buffer)
        .map_err(|e| Error::ModelLoadError(format!("Failed to parse safetensors: {}", e)))?;

    // Convert to Candle tensors
    let mut weights = HashMap::new();
    let device = Device::Cpu;

    for name in safetensors.names() {
        let view = safetensors
            .tensor(name)
            .map_err(|e| Error::ModelLoadError(format!("Failed to get tensor {}: {}", name, e)))?;

        let dtype = checkpoint_dtype(view.dtype())?;

        let tensor =
            Tensor::from_raw_buffer(view.data(), dtype, view.shape(), &device).map_err(|e| {
                Error::ModelLoadError(format!("Failed to create tensor {}: {}", name, e))
            })?;

        weights.insert(name.to_string(), tensor);
    }

    Ok(weights)
}

/// Extract weights with a specific prefix
pub fn extract_prefix(weights: &HashMap<String, Tensor>, prefix: &str) -> HashMap<String, Tensor> {
    weights
        .iter()
        .filter(|(k, _)| k.starts_with(prefix))
        .map(|(k, v)| {
            let new_key = k.strip_prefix(prefix).unwrap_or(k).to_string();
            (new_key, v.clone())
        })
        .collect()
}

/// Rename keys in weights map
pub fn rename_keys(
    weights: HashMap<String, Tensor>,
    renames: &HashMap<String, String>,
) -> HashMap<String, Tensor> {
    weights
        .into_iter()
        .map(|(k, v)| {
            let new_key = renames.get(&k).cloned().unwrap_or(k);
            (new_key, v)
        })
        .collect()
}

/// Model state dict wrapper
#[derive(Debug, Clone)]
pub struct StateDict {
    data: HashMap<String, Tensor>,
}

impl StateDict {
    pub fn new(data: HashMap<String, Tensor>) -> Self {
        Self { data }
    }

    pub fn get(&self, key: &str) -> Result<&Tensor> {
        self.data
            .get(key)
            .ok_or_else(|| Error::ModelLoadError(format!("Key '{}' not found in state dict", key)))
    }

    pub fn remove(&mut self, key: &str) -> Result<Tensor> {
        self.data
            .remove(key)
            .ok_or_else(|| Error::ModelLoadError(format!("Key '{}' not found in state dict", key)))
    }

    pub fn contains(&self, key: &str) -> bool {
        self.data.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.data.keys()
    }

    /// Get a tensor and reshape it
    pub fn get_reshaped(&self, key: &str, shape: &[usize]) -> Result<Tensor> {
        let tensor = self.get(key)?;
        tensor
            .reshape(shape)
            .map_err(|e| Error::ModelLoadError(format!("Failed to reshape {}: {}", key, e)))
    }

    /// Get embedding weights
    pub fn get_embedding(&self, key: &str) -> Result<Embedding> {
        let weight = self.get(key)?.clone();
        Ok(Embedding::new(weight))
    }

    /// Get linear layer weights
    pub fn get_linear(&self, prefix: &str) -> Result<Linear> {
        let weight = self.get(&format!("{}.weight", prefix))?.clone();
        let bias = self.get(&format!("{}.bias", prefix)).ok().cloned();
        Ok(Linear::new(weight, bias))
    }

    /// Get layer norm weights
    pub fn get_layer_norm(&self, prefix: &str) -> Result<LayerNorm> {
        let weight = self.get(&format!("{}.weight", prefix))?.clone();
        let bias = self.get(&format!("{}.bias", prefix))?.clone();
        Ok(LayerNorm::new(weight, bias))
    }

    /// Get weight-parameterized conv1d for BigVGAN/SoVITS
    pub fn get_conv1d_weight_norm(&self, prefix: &str) -> Result<Conv1dWeightNorm> {
        let weight_g = self.get(&format!("{}.weight_g", prefix))?.clone();
        let weight_v = self.get(&format!("{}.weight_v", prefix))?.clone();
        let bias = self.get(&format!("{}.bias", prefix)).ok().cloned();

        // Infer kernel size from weight_v shape [out_channels, in_channels, kernel_size]
        let weight_v_shape = weight_v.dims();
        let kernel_size = if weight_v_shape.len() >= 3 {
            weight_v_shape[2]
        } else {
            1
        };

        // Calculate padding to maintain sequence length: padding = (kernel_size - 1) / 2
        let padding = (kernel_size - 1) / 2;

        Conv1dWeightNorm::new_with_cached(weight_g, weight_v, bias, 1, padding, 1)
    }

    /// Get internal HashMap for VarBuilder
    pub fn as_hash_map(&self) -> &HashMap<String, Tensor> {
        &self.data
    }
}

/// Embedding layer
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Tensor,
}

impl Embedding {
    pub fn new(weight: Tensor) -> Self {
        Self { weight }
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.embedding(input)
    }

    /// Lookup embeddings for input indices
    /// Handles both 1D `[seq_len]` and 2D `[batch, seq_len]` inputs
    /// Output: [batch, seq_len, hidden_dim] or [seq_len, hidden_dim] for 1D input
    pub fn embedding(&self, input: &Tensor) -> Result<Tensor> {
        let input_dims = input.dims();

        if input_dims.len() == 1 {
            // 1D input: [seq_len] -> [seq_len, hidden_dim]
            let seq_len = input_dims[0];
            let indices: Vec<i64> = input.to_vec1()?;
            let mut result = Vec::with_capacity(seq_len);
            for &idx in &indices {
                let emb = self.weight.get(idx as usize)?;
                result.push(emb);
            }
            Ok(Tensor::stack(&result, 0)?)
        } else if input_dims.len() == 2 {
            // 2D input: [batch, seq_len] -> [batch, seq_len, hidden_dim]
            let batch = input_dims[0];
            let seq_len = input_dims[1];
            let mut result = Vec::with_capacity(batch);
            for b in 0..batch {
                let batch_indices: Vec<i64> = input.narrow(0, b, 1)?.squeeze(0)?.to_vec1()?;
                let mut batch_embs = Vec::with_capacity(seq_len);
                for &idx in &batch_indices {
                    let emb = self.weight.get(idx as usize)?;
                    batch_embs.push(emb);
                }
                let batch_tensor = Tensor::stack(&batch_embs, 0)?;
                result.push(batch_tensor);
            }
            Ok(Tensor::stack(&result, 0)?)
        } else {
            use candle_core::Shape;
            Err(candle_core::Error::UnexpectedShape {
                msg: "Embedding input must be 1D or 2D".to_string(),
                expected: Shape::from(&[1usize]),
                got: Shape::from(input.dims()),
            }
            .into())
        }
    }

    pub fn num_embeddings(&self) -> usize {
        self.weight.dims()[0]
    }

    pub fn embedding_dim(&self) -> usize {
        self.weight.dims()[1]
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (ak, bk) in ac.iter().zip(bc) {
        s0 += ak[0] * bk[0];
        s1 += ak[1] * bk[1];
        s2 += ak[2] * bk[2];
        s3 += ak[3] * bk[3];
    }
    let mut tail = 0.0f32;
    for (&av, &bv) in ar.iter().zip(br) {
        tail += av * bv;
    }
    (s0 + s1) + (s2 + s3) + tail
}

fn eval_cpu_gemv(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_features];
    if out_features * in_features >= 262_144 {
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let start_o = chunk_idx * 64;
                for (local_o, dst) in chunk.iter_mut().enumerate() {
                    let o = start_o + local_o;
                    let row = &w[o * in_features..(o + 1) * in_features];
                    let sum = dot_f32(row, x);
                    *dst = match bias {
                        Some(b) => sum + b[o],
                        None => sum,
                    };
                }
            });
    } else {
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &w[o * in_features..(o + 1) * in_features];
            let sum = dot_f32(row, x);
            *dst = match bias {
                Some(b) => sum + b[o],
                None => sum,
            };
        }
    }
    out
}

struct FusedCpuGemvNoBias {
    out_shape: Shape,
}

impl candle_core::CustomOp2 for FusedCpuGemvNoBias {
    fn name(&self) -> &'static str {
        "fused-cpu-gemv"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let (Some((ox1, ox2)), Some((ow1, ow2))) =
            (l1.contiguous_offsets(), l2.contiguous_offsets())
        else {
            candle_core::bail!("fused-cpu-gemv requires contiguous input and weight");
        };
        let (CpuStorage::F32(x), CpuStorage::F32(w)) = (s1, s2) else {
            return Err(candle_core::Error::UnsupportedDTypeForOp(
                s1.dtype(),
                self.name(),
            ));
        };
        let (out_features, in_features) = l2.shape().dims2()?;
        let out = eval_cpu_gemv(&x[ox1..ox2], &w[ow1..ow2], None, out_features, in_features);
        Ok((CpuStorage::F32(out), self.out_shape.clone()))
    }
}

struct FusedCpuGemvBias {
    out_shape: Shape,
}

impl candle_core::CustomOp3 for FusedCpuGemvBias {
    fn name(&self) -> &'static str {
        "fused-cpu-gemv-bias"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let (Some((ox1, ox2)), Some((ow1, ow2)), Some((ob1, ob2))) = (
            l1.contiguous_offsets(),
            l2.contiguous_offsets(),
            l3.contiguous_offsets(),
        ) else {
            candle_core::bail!("fused-cpu-gemv-bias requires contiguous input, weight, and bias");
        };
        let (CpuStorage::F32(x), CpuStorage::F32(w), CpuStorage::F32(b)) = (s1, s2, s3) else {
            return Err(candle_core::Error::UnsupportedDTypeForOp(
                s1.dtype(),
                self.name(),
            ));
        };
        let (out_features, in_features) = l2.shape().dims2()?;
        let out = eval_cpu_gemv(
            &x[ox1..ox2],
            &w[ow1..ow2],
            Some(&b[ob1..ob2]),
            out_features,
            in_features,
        );
        Ok((CpuStorage::F32(out), self.out_shape.clone()))
    }
}

/// Linear layer
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let input_dims = input.dims();
        let out_features = self.weight.dim(0)?;

        // Single-row CPU F32 GEMV fast path (autoregressive decode: [1, 1, hidden] or [1, hidden]).
        // Fuses `x @ W^T + bias` into one contiguous row-dot pass without Rayon barrier overhead.
        // Any shape mismatch falls through to the Candle path so errors stay identical.
        let weight_matches_input =
            self.weight.rank() == 2 && input_dims.last().copied() == Some(self.weight.dims()[1]);
        let single_row_shape = match input_dims {
            [1, 1, _] => Some(Shape::from((1usize, 1usize, out_features))),
            [1, _] => Some(Shape::from((1usize, out_features))),
            _ => None,
        };
        if let Some(out_shape) = single_row_shape
            && weight_matches_input
            && input.device().is_cpu()
            && self.weight.device().is_cpu()
            && input.dtype() == DType::F32
            && self.weight.dtype() == DType::F32
            && input.is_contiguous()
            && self.weight.is_contiguous()
        {
            match &self.bias {
                Some(bias)
                    if bias.device().is_cpu()
                        && bias.dtype() == DType::F32
                        && bias.dims() == [out_features]
                        && bias.is_contiguous() =>
                {
                    return input
                        .apply_op3_no_bwd(&self.weight, bias, &FusedCpuGemvBias { out_shape })
                        .map_err(Into::into);
                }
                None => {
                    return input
                        .apply_op2_no_bwd(&self.weight, &FusedCpuGemvNoBias { out_shape })
                        .map_err(Into::into);
                }
                _ => {}
            }
        }

        // Matrix multiplication: input @ weight.T
        // Handle both 2D [batch, hidden] and 3D [batch, seq, hidden] inputs
        let weight_t = self.weight.t()?;

        let output = if input_dims.len() == 3 {
            // 3D input: [batch, seq, hidden] -> reshape to [batch*seq, hidden] -> matmul -> reshape back
            let (batch, seq, hidden) = (input_dims[0], input_dims[1], input_dims[2]);
            let flat = input.reshape((batch * seq, hidden))?;
            let result = flat.matmul(&weight_t)?;
            result.reshape((batch, seq, out_features))?
        } else {
            // 2D input: [batch, hidden]
            input.matmul(&weight_t)?
        };

        match &self.bias {
            Some(bias) => {
                let bias_len = bias.dim(0)?;
                // Convert bias to match output dtype
                let bias_converted = bias.to_dtype(output.dtype())?;
                if output.dims().len() == 3 {
                    let bias_reshaped = bias_converted.reshape(&[1, 1, bias_len])?;
                    Ok(output.broadcast_add(&bias_reshaped)?)
                } else {
                    let bias_reshaped = bias_converted.reshape(&[1, bias_len])?;
                    Ok(output.broadcast_add(&bias_reshaped)?)
                }
            }
            None => Ok(output),
        }
    }

    pub fn in_features(&self) -> usize {
        let dims = self.weight.dims();
        if dims.len() >= 2 { dims[1] } else { 0 }
    }

    pub fn out_features(&self) -> usize {
        self.weight.dims()[0]
    }
}

/// Layer normalization
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    pub fn new(weight: Tensor, bias: Tensor) -> Self {
        Self {
            weight,
            bias,
            eps: 1e-5,
        }
    }

    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let input_dims = input.dims();
        let rank = input_dims.len();
        let norm_dim = self.weight.dims1()?;
        let last = rank.checked_sub(1).ok_or_else(|| {
            candle_core::Error::Msg("layer norm requires a non-scalar input".into())
        })?;
        // Preserve the existing layout inference for callers. Channels-first
        // tensors need an explicit axis when time and channel sizes coincide.
        let axis = if input_dims[last] != norm_dim && rank >= 3 && input_dims[1] == norm_dim {
            1
        } else {
            last
        };
        self.forward_on_axis(input, axis)
    }

    /// Normalize the channel axis of a [batch, channels, time] tensor.
    pub fn forward_channels_first(&self, input: &Tensor) -> Result<Tensor> {
        input.dims3()?;
        self.forward_on_axis(input, 1)
    }
}

struct FusedChannelsFirstLayerNorm {
    eps: f32,
}

impl candle_core::CustomOp3 for FusedChannelsFirstLayerNorm {
    fn name(&self) -> &'static str {
        "fused-channels-first-layer-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &candle_core::CpuStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CpuStorage,
        l2: &candle_core::Layout,
        s3: &candle_core::CpuStorage,
        l3: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;

        let (batch, channels, time) = l1.shape().dims3()?;
        let Some((o1, o2)) = l1.contiguous_offsets() else {
            candle_core::bail!("fused-channels-first-layer-norm requires contiguous input");
        };
        let Some((ow1, ow2)) = l2.contiguous_offsets() else {
            candle_core::bail!("fused-channels-first-layer-norm requires contiguous weight");
        };
        let Some((ob1, ob2)) = l3.contiguous_offsets() else {
            candle_core::bail!("fused-channels-first-layer-norm requires contiguous bias");
        };

        let (
            candle_core::CpuStorage::F32(x_all),
            candle_core::CpuStorage::F32(w_all),
            candle_core::CpuStorage::F32(b_all),
        ) = (s1, s2, s3)
        else {
            return Err(candle_core::Error::UnsupportedDTypeForOp(
                s1.dtype(),
                self.name(),
            ));
        };

        let x = &x_all[o1..o2];
        let w = &w_all[ow1..ow2];
        let b = &b_all[ob1..ob2];

        let mut out = vec![0.0f32; batch * channels * time];
        if channels == 0 || time == 0 {
            return Ok((candle_core::CpuStorage::F32(out), l1.shape().clone()));
        }

        let inv_c = 1.0f32 / channels as f32;
        let mut mean = vec![0.0f32; time];
        let mut inv_std = vec![0.0f32; time];

        for bi in 0..batch {
            let base = bi * channels * time;
            mean.fill(0.0);
            for ci in 0..channels {
                let row = &x[base + ci * time..base + (ci + 1) * time];
                for (m, &v) in mean.iter_mut().zip(row) {
                    *m += v;
                }
            }
            for m in &mut mean {
                *m *= inv_c;
            }

            inv_std.fill(0.0);
            for ci in 0..channels {
                let row = &x[base + ci * time..base + (ci + 1) * time];
                for ((acc, &v), &m) in inv_std.iter_mut().zip(row).zip(&mean) {
                    let d = v - m;
                    *acc += d * d;
                }
            }
            for v in &mut inv_std {
                *v = (*v * inv_c + self.eps).sqrt().recip();
            }

            for ci in 0..channels {
                let wc = w[ci];
                let bc = b[ci];
                let row = &x[base + ci * time..base + (ci + 1) * time];
                let out_row = &mut out[base + ci * time..base + (ci + 1) * time];
                for (((dst, &v), &m), &istd) in out_row.iter_mut().zip(row).zip(&mean).zip(&inv_std)
                {
                    *dst = (v - m) * istd * wc + bc;
                }
            }
        }

        Ok((candle_core::CpuStorage::F32(out), l1.shape().clone()))
    }
}

impl LayerNorm {
    fn forward_on_axis(&self, input: &Tensor, axis: usize) -> Result<Tensor> {
        let rank = input.rank();
        let norm_dim = self.weight.dims1()?;
        if input.dim(axis)? != norm_dim || self.bias.dims1()? != norm_dim {
            return Err(candle_core::Error::Msg(format!(
                "layer norm axis {axis} must match weight and bias size {norm_dim}"
            ))
            .into());
        }

        // Transformer tensors are contiguous and normalize the last dimension. Use
        // Candle's fused kernel here: besides reducing temporary tensors, it avoids
        // broadcast stride metadata that cannot safely outlive CUDA graph capture.
        if axis == rank - 1 && input.is_contiguous() {
            let output_dtype = input.dtype();
            let norm_input = input.to_dtype(self.weight.dtype())?;
            return candle_nn::ops::layer_norm(
                &norm_input,
                &self.weight,
                &self.bias,
                self.eps as f32,
            )
            .and_then(|output| output.to_dtype(output_dtype))
            .map_err(Into::into);
        }

        // Fused channels-first CPU fast path for SoVITS EncP ([batch, channels, time], axis = 1).
        if axis == 1
            && rank == 3
            && input.is_contiguous()
            && input.device().is_cpu()
            && input.dtype() == DType::F32
            && self.weight.dtype() == DType::F32
            && self.bias.dtype() == DType::F32
            && self.weight.is_contiguous()
            && self.bias.is_contiguous()
            && self.weight.device().is_cpu()
            && self.bias.device().is_cpu()
        {
            return input
                .apply_op3_no_bwd(
                    &self.weight,
                    &self.bias,
                    &FusedChannelsFirstLayerNorm {
                        eps: self.eps as f32,
                    },
                )
                .map_err(Into::into);
        }

        let mean = input.mean_keepdim(axis)?;
        let centered = input.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(axis)?;
        let std = var.affine(1.0, self.eps)?.sqrt()?;
        let normalized = centered.broadcast_div(&std)?;

        // Apply weight and bias with proper shape
        let mut shape = vec![1; rank];
        shape[axis] = norm_dim;

        let weight = self
            .weight
            .to_device(input.device())?
            .to_dtype(normalized.dtype())?;
        let bias = self
            .bias
            .to_device(input.device())?
            .to_dtype(normalized.dtype())?;
        let weight_reshaped = weight.reshape(&*shape)?;
        let bias_reshaped = bias.reshape(&*shape)?;

        let output = normalized.broadcast_mul(&weight_reshaped)?;
        output.broadcast_add(&bias_reshaped).map_err(|e| e.into())
    }
}

/// 2D Convolution layer
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
}

impl Conv1d {
    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Self {
        Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let output = conv1d_forward(
            input,
            &self.weight,
            self.padding,
            self.stride,
            self.dilation,
        )?;

        match &self.bias {
            Some(bias) => {
                let bias_len = bias.dims()[0];
                let bias_reshaped = bias.reshape(&[1, bias_len, 1])?;
                Ok(output.broadcast_add(&bias_reshaped)?)
            }
            None => Ok(output),
        }
    }
}

/// Weight-parameterized Conv1d for BigVGAN/SoVITS
/// Uses weight_g (norm) and weight_v (direction) decomposition
/// Caches pre-computed weight to avoid recomputing norm on every forward pass
#[derive(Debug, Clone)]
pub struct Conv1dWeightNorm {
    pub weight_g: Tensor,
    pub weight_v: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    /// Effective weight cached during loading, including regular checkpoint tensors.
    cached_weight: Option<Tensor>,
}

impl Conv1dWeightNorm {
    pub fn new(
        weight_g: Tensor,
        weight_v: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Self {
        Self {
            weight_g,
            weight_v,
            bias,
            stride,
            padding,
            dilation,
            cached_weight: None,
        }
    }

    /// Load regular convolution weights verbatim, including all-zero rows.
    pub fn load_regular(
        state_dict: &StateDict,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let weight = state_dict.get(&format!("{prefix}.weight"))?;
        if weight.dims().len() != 3 || weight.dims().contains(&0) {
            return Err(Error::ModelLoadError(format!(
                "{prefix}.weight must have nonempty [out_channels, in_channels, kernel] dimensions, got {:?}",
                weight.dims()
            )));
        }
        let (out_channels, _, kernel_size) = weight.dims3()?;
        let bias = state_dict.get(&format!("{prefix}.bias")).ok();
        if let Some(bias) = bias
            && bias.dims() != [out_channels]
        {
            return Err(Error::ModelLoadError(format!(
                "{prefix}.bias must have shape [{out_channels}], got {:?}",
                bias.dims()
            )));
        }
        let weight = weight.to_device(device)?.to_dtype(dtype)?.contiguous()?;
        let weight_g = weight
            .sqr()?
            .sum(D::Minus1)?
            .sum(D::Minus1)?
            .sqrt()?
            .reshape((out_channels, 1, 1))?;
        let bias = bias
            .map(|t| t.to_device(device).and_then(|t| t.to_dtype(dtype)))
            .transpose()?;

        // Cache raw weights: normalizing a zero row would introduce NaNs.
        Ok(Self {
            weight_g,
            weight_v: weight.clone(),
            bias,
            stride: 1,
            padding: (kernel_size - 1) / 2,
            dilation: 1,
            cached_weight: Some(weight),
        })
    }

    /// Create with pre-computed weight (preferred for inference)
    pub fn new_with_cached(
        weight_g: Tensor,
        weight_v: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<Self> {
        // Compute weight once during construction
        let v_squared = weight_v.sqr()?;
        let v_norm = v_squared.sum(D::Minus1)?.sum(D::Minus1)?.sqrt()?;
        let out_channels = weight_v.dims()[0];
        let v_norm_reshaped = v_norm.reshape((out_channels, 1, 1))?;
        let v_normalized = weight_v.broadcast_div(&v_norm_reshaped)?;
        let weight = v_normalized.broadcast_mul(&weight_g)?;

        Ok(Self {
            weight_g,
            weight_v,
            bias,
            stride,
            padding,
            dilation,
            cached_weight: Some(weight),
        })
    }

    /// Compute actual weight from g/v decomposition
    pub fn get_weight(&self) -> Result<Tensor> {
        // Use cached weight if available
        if let Some(ref w) = self.cached_weight {
            return Ok(w.clone());
        }

        // weight = (weight_v / ||weight_v||) * weight_g
        // weight_g: [out_channels, in_channels, kernel] (same shape as weight_v)
        // weight_v: [out_channels, in_channels, kernel]
        // Need to compute norm per output channel

        // Compute ||weight_v|| per output channel
        // weight_v: [out_ch, in_ch, kernel] -> norm: [out_ch]
        let v_squared = self.weight_v.sqr()?;
        // Sum over in_channels and kernel dimensions (dims 1 and 2)
        let v_sum_in = v_squared.sum(D::Minus1)?; // [out_ch, in_ch] -> [out_ch]
        let v_sum = v_sum_in.sum(D::Minus1)?; // [out_ch]
        let v_norm = v_sum.sqrt()?; // [out_ch]

        // Reshape v_norm to [out_ch, 1, 1] for broadcasting
        let weight_v_dims = self.weight_v.dims();
        let out_channels = weight_v_dims[0];
        let v_norm_reshaped = v_norm.reshape((out_channels, 1, 1))?;

        // weight = weight_v / v_norm * weight_g
        let v_normalized = self.weight_v.broadcast_div(&v_norm_reshaped)?;
        Ok(v_normalized.broadcast_mul(&self.weight_g)?)
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let weight = self.get_weight()?;
        let output = conv1d_forward(input, &weight, self.padding, self.stride, self.dilation)?;

        match &self.bias {
            Some(bias) => {
                let bias_len = bias.dims()[0];
                let bias_reshaped = bias.reshape(&[1, bias_len, 1])?;
                Ok(output.broadcast_add(&bias_reshaped)?)
            }
            None => Ok(output),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_convolution_preserves_loaded_weights_and_forward_values() -> Result<()> {
        let device = Device::Cpu;
        let values = [[3f32, 4.0, 2.0], [-6.0, 8.0, -2.0]];
        let weight = Tensor::new(&values, &device)?.reshape((2, 1, 3))?;
        let samples = [[2f32, -1.0, 0.5, 3.0], [-0.5, 0.25, 2.0, -2.0]];
        let input = Tensor::new(&samples, &device)?.reshape((2, 1, 4))?;
        for with_bias in [false, true] {
            let bias = if with_bias { [0.5f32, -1.25] } else { [0.0; 2] };
            let mut data = HashMap::from([("conv.weight".into(), weight.clone())]);
            if with_bias {
                data.insert("conv.bias".into(), Tensor::new(&bias, &device)?);
            }
            let conv =
                Conv1dWeightNorm::load_regular(&StateDict::new(data), "conv", &device, DType::F32)?;
            assert_eq!(
                conv.get_weight()?.to_vec3::<f32>()?,
                weight.to_vec3::<f32>()?
            );
            let mut expected = Vec::new();
            for sample in samples {
                for (channel, weights) in values.iter().enumerate() {
                    for time in 0..4 {
                        let mut sum = f64::from(bias[channel]);
                        for (tap, &weight) in weights.iter().enumerate() {
                            let position = time as isize + tap as isize - 1;
                            if (0..4).contains(&position) {
                                sum += f64::from(weight) * f64::from(sample[position as usize]);
                            }
                        }
                        expected.push(sum as f32);
                    }
                }
            }
            let output = conv.forward(&input)?;
            assert_eq!(output.dims(), &[2, 2, 4]);
            assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, expected);
        }
        Ok(())
    }

    #[test]
    fn regular_convolution_keeps_zero_weight_channels_finite() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::new(&[[[3f32, 4.0, 0.0]], [[0.0, 0.0, 0.0]]], &device)?;
        let data = HashMap::from([
            ("conv.weight".into(), weight),
            ("conv.bias".into(), Tensor::new(&[0.5f32, -0.25], &device)?),
        ]);
        let conv =
            Conv1dWeightNorm::load_regular(&StateDict::new(data), "conv", &device, DType::F32)?;
        let output = conv.forward(&Tensor::new(&[[[2f32, -1.0, 0.5, 3.0]]], &device)?)?;
        let values = output.to_vec3::<f32>()?;
        assert!(
            values
                .iter()
                .flatten()
                .flatten()
                .all(|value| value.is_finite())
        );
        assert_eq!(values[0][1], [-0.25; 4]);
        Ok(())
    }

    #[test]
    fn regular_convolution_rejects_invalid_weight_shapes() -> Result<()> {
        for shape in [
            &[][..],
            &[2, 3][..],
            &[1, 1, 0][..],
            &[0, 1, 3][..],
            &[1, 0, 3][..],
        ] {
            let weights = StateDict::new(HashMap::from([(
                "conv.weight".into(),
                Tensor::zeros(shape, DType::F32, &Device::Cpu)?,
            )]));
            let error = Conv1dWeightNorm::load_regular(&weights, "conv", &Device::Cpu, DType::F32)
                .expect_err("invalid raw convolution weights must fail at loading");
            assert!(
                matches!(error, Error::ModelLoadError(_)),
                "{shape:?}: {error}"
            );
            assert!(error.to_string().contains("conv.weight"));
        }
        Ok(())
    }

    #[test]
    fn regular_convolution_rejects_invalid_bias_shapes() -> Result<()> {
        for shape in [&[][..], &[1][..], &[1, 2][..]] {
            let weights = StateDict::new(HashMap::from([
                (
                    "conv.weight".into(),
                    Tensor::ones((2, 1, 3), DType::F32, &Device::Cpu)?,
                ),
                (
                    "conv.bias".into(),
                    Tensor::zeros(shape, DType::F32, &Device::Cpu)?,
                ),
            ]));
            let error = Conv1dWeightNorm::load_regular(&weights, "conv", &Device::Cpu, DType::F32)
                .expect_err("a regular convolution needs one bias value per output channel");
            assert!(
                matches!(error, Error::ModelLoadError(_)),
                "{shape:?}: {error}"
            );
            assert!(error.to_string().contains("conv.bias"));
        }
        Ok(())
    }

    #[test]
    fn channels_first_layer_norm_handles_equal_channels_and_time() -> Result<()> {
        let device = Device::Cpu;
        let channels = 192;
        let norm = LayerNorm::new(
            Tensor::ones(channels, DType::F32, &device)?,
            Tensor::zeros(channels, DType::F32, &device)?,
        );
        for time in [190, 192, 194] {
            let input = Tensor::arange(0f32, (channels * time) as f32, &device)?
                .reshape((1, channels, time))?;
            let mean = input.mean_keepdim(1)?;
            let centered = input.broadcast_sub(&mean)?;
            let std = centered
                .sqr()?
                .mean_keepdim(1)?
                .affine(1.0, norm.eps)?
                .sqrt()?;
            let expected = centered.broadcast_div(&std)?;
            let actual = norm.forward_channels_first(&input)?;
            let max_error = actual
                .sub(&expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(max_error < 1e-5, "time={time}, max_error={max_error}");
        }
        Ok(())
    }

    #[test]
    fn layer_norm_layouts_match_explicit_reference_with_affine_parameters() -> Result<()> {
        let device = Device::Cpu;
        let norm = LayerNorm::new(
            Tensor::new(&[0.5f32, 1.5, -1.0], &device)?,
            Tensor::new(&[1f32, -0.2, 3.0], &device)?,
        );
        let input = Tensor::arange(0f32, 18f32, &device)?.reshape((2, 3, 3))?;
        // Square shapes must still distinguish [B, T, C] from [B, C, T].
        for channels_first in [false, true] {
            let last_axis_input = if channels_first {
                input.transpose(1, 2)?.contiguous()?
            } else {
                input.clone()
            };
            let expected = candle_nn::ops::layer_norm(
                &last_axis_input,
                &norm.weight,
                &norm.bias,
                norm.eps as f32,
            )?;
            let expected = if channels_first {
                expected.transpose(1, 2)?
            } else {
                expected
            };
            let actual = if channels_first {
                norm.forward_channels_first(&input)?
            } else {
                norm.forward(&input)?
            };
            let max_error = actual
                .sub(&expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                max_error < 1e-5,
                "channels_first={channels_first}, max_error={max_error}"
            );
        }
        assert!(
            norm.forward_channels_first(&Tensor::zeros((1, 4, 3), DType::F32, &device)?)
                .is_err()
        );
        assert!(
            norm.forward_channels_first(&Tensor::zeros((3, 3), DType::F32, &device)?)
                .is_err()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn channels_first_layer_norm_cuda_matches_cpu_at_length_boundary() -> Result<()> {
        let cpu = Device::Cpu;
        let cuda = Device::new_cuda(0)?;
        let channels = 192;
        let weight = Tensor::arange(0f32, channels as f32, &cpu)?.affine(0.01, 0.5)?;
        let bias = weight.affine(0.1, -0.2)?;
        let cpu_norm = LayerNorm::new(weight.clone(), bias.clone());
        let cuda_norm = LayerNorm::new(weight.to_device(&cuda)?, bias.to_device(&cuda)?);
        for time in [190, 192, 194] {
            let input = Tensor::arange(0f32, (2 * channels * time) as f32, &cpu)?
                .affine(0.17, -1.0)?
                .sin()?
                .reshape((2, time, channels))?
                .transpose(1, 2)?;
            let expected = cpu_norm.forward_channels_first(&input)?;
            let actual = cuda_norm
                .forward_channels_first(&input.to_device(&cuda)?)?
                .to_device(&cpu)?;
            let max_error = actual
                .sub(&expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(max_error < 1e-5, "time={time}, max_error={max_error}");
        }
        Ok(())
    }

    #[test]
    fn weight_buffer_matches_file_loader_and_rejects_corruption() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.safetensors");
        let float = Tensor::new(&[0.5f32, -2.0], &Device::Cpu)?;
        let int = Tensor::new(&[1i64, i64::MIN], &Device::Cpu)?;
        let weights = HashMap::from([
            ("f32".to_string(), float.clone()),
            ("f16".to_string(), float.to_dtype(DType::F16)?),
            ("bf16".to_string(), float.to_dtype(DType::BF16)?),
            ("i64".to_string(), int.clone()),
        ]);
        candle_core::safetensors::save(&weights, &path)?;
        let bytes = std::fs::read(&path).unwrap();
        for loaded in [decode_safetensors(&bytes)?, load_safetensors(&path)?] {
            for (name, expected) in &weights {
                assert_eq!(loaded[name].dtype(), expected.dtype(), "{name}");
                assert_eq!(loaded[name].dims(), expected.dims(), "{name}");
            }
            for name in ["f32", "f16", "bf16"] {
                assert_eq!(
                    loaded[name].to_dtype(DType::F32)?.to_vec1::<f32>()?,
                    float.to_vec1::<f32>()?,
                    "{name}"
                );
            }
            assert_eq!(loaded["i64"].to_vec1::<i64>()?, int.to_vec1::<i64>()?);
        }

        let missing = dir.path().join("missing.safetensors");
        assert!(matches!(
            load_safetensors(&missing),
            Err(Error::ModelLoadError(_))
        ));
        let truncated = &bytes[..bytes.len() - 1];
        assert!(matches!(
            decode_safetensors(truncated),
            Err(Error::ModelLoadError(_))
        ));
        for invalid in [truncated, &b"invalid checkpoint header"[..]] {
            std::fs::write(&path, invalid).unwrap();
            assert!(matches!(
                load_safetensors(&path),
                Err(Error::ModelLoadError(_))
            ));
        }
        Tensor::new(&[1u8], &Device::Cpu)?.save_safetensors("u8", &path)?;
        assert!(
            matches!(load_safetensors(&path), Err(Error::ModelLoadError(error)) if error.contains("Unsupported dtype"))
        );
        Ok(())
    }

    #[test]
    fn test_state_dict() {
        let device = Device::Cpu;
        let mut data = HashMap::new();
        data.insert(
            "layer.weight".to_string(),
            Tensor::ones((10, 5), DType::F32, &device).unwrap(),
        );
        data.insert(
            "layer.bias".to_string(),
            Tensor::zeros(5, DType::F32, &device).unwrap(),
        );

        let sd = StateDict::new(data);
        assert!(sd.contains("layer.weight"));
        assert!(sd.contains("layer.bias"));
        assert!(!sd.contains("nonexistent"));
    }

    #[test]
    fn parallel_im2col_and_pointwise_conv_match_candle() -> Result<()> {
        let device = Device::Cpu;
        let channels = 16;
        let length = 4_096;
        let input = Tensor::arange(0f32, (channels * length) as f32, &device)?
            .affine(0.001, -0.5)?
            .reshape((1, channels, length))?;

        for (kernel, dilation) in [(1, 1), (3, 1), (7, 3)] {
            let padding = dilation * (kernel - 1) / 2;
            let weight = Tensor::arange(0f32, (channels * channels * kernel) as f32, &device)?
                .affine(0.0001, -0.02)?
                .reshape((channels, channels, kernel))?;
            let expected = input.conv1d(&weight, padding, 1, dilation, 1)?;
            let actual = conv1d_forward(&input, &weight, padding, 1, dilation)?;
            let max_error = actual
                .sub(&expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                max_error < 1e-5,
                "kernel={kernel} dilation={dilation}: maximum error was {max_error}"
            );
        }

        // Verify batch > 1 pointwise 1x1 broadcast_matmul branch as well.
        let batched = Tensor::arange(0f32, (2 * channels * 64) as f32, &device)?
            .affine(0.01, -1.0)?
            .reshape((2, channels, 64))?;
        let w1 = Tensor::arange(0f32, (24 * channels) as f32, &device)?
            .affine(0.005, -0.3)?
            .reshape((24, channels, 1))?;
        let expected_b = batched.conv1d(&w1, 0, 1, 1, 1)?;
        let actual_b = conv1d_forward(&batched, &w1, 0, 1, 1)?;
        let max_error_b = actual_b
            .sub(&expected_b)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(max_error_b < 1e-5, "batched 1x1 error was {max_error_b}");
        Ok(())
    }

    #[test]
    fn single_row_cpu_gemv_rejects_mismatched_shapes_like_matmul() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::ones((4, 3), DType::F32, &device)?;
        let linear = Linear::new(weight.clone(), None);
        assert!(
            linear
                .forward(&Tensor::ones((1, 5), DType::F32, &device)?)
                .is_err()
        );
        assert!(
            linear
                .forward(&Tensor::ones((1, 1, 2), DType::F32, &device)?)
                .is_err()
        );

        let input = Tensor::ones((1, 3), DType::F32, &device)?;
        let scalar = Tensor::new(1f32, &device)?;
        for invalid in [
            Linear::new(scalar.clone(), None),
            Linear::new(weight.clone(), Some(scalar)),
            Linear::new(weight, Some(Tensor::ones(2, DType::F32, &device)?)),
        ] {
            assert!(invalid.forward(&input).is_err());
        }
        Ok(())
    }

    #[test]
    fn single_row_cpu_gemv_linear_matches_batched_matmul_in_both_serial_and_parallel_regimes()
    -> Result<()> {
        let device = Device::Cpu;
        // (65, 37) exercises serial + remainder tail (< 262_144); (520, 515) exercises parallel (>= 262_144).
        for (out_f, in_f) in [(65usize, 37usize), (520, 515)] {
            let w_vals: Vec<f32> = (0..out_f * in_f)
                .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.01)
                .collect();
            let weight = Tensor::from_vec(w_vals, (out_f, in_f), &device)?;
            let bias_vals: Vec<f32> = (0..out_f)
                .map(|i| (((i * 13 + 3) % 41) as f32 - 20.0) * 0.02)
                .collect();
            let bias_t = Tensor::from_vec(bias_vals, out_f, &device)?;
            let x_vals: Vec<f32> = (0..in_f)
                .map(|i| (((i * 23 + 11) % 89) as f32 - 44.0) * 0.01)
                .collect();
            let row0 = Tensor::from_vec(x_vals, (1, in_f), &device)?;
            let row1 = Tensor::zeros((1, in_f), DType::F32, &device)?;
            let two_rows = Tensor::cat(&[&row0, &row1], 0)?;

            for with_bias in [false, true] {
                let linear = Linear::new(weight.clone(), with_bias.then(|| bias_t.clone()));
                // Multi-row input bypasses single-row GEMV and uses standard Candle matmul.
                let expected = linear.forward(&two_rows)?.narrow(0, 0, 1)?;
                let actual_2d = linear.forward(&row0)?;
                let actual_3d = linear.forward(&row0.unsqueeze(0)?)?.squeeze(0)?;

                for (tag, actual) in [("2d", &actual_2d), ("3d", &actual_3d)] {
                    let diff = actual
                        .sub(&expected)?
                        .abs()?
                        .flatten_all()?
                        .max(0)?
                        .to_scalar::<f32>()?;
                    assert!(
                        diff < 1e-5,
                        "({out_f}x{in_f}, bias={with_bias}, {tag}) diff={diff}"
                    );
                }
            }
        }
        Ok(())
    }
}
