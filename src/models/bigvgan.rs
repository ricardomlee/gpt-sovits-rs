//! BigVGAN v2, 100 mel bands and a 256-sample hop at 24 kHz (SoVITS v3).

use super::sovits_decoder::conv_transpose1d;
use crate::utils::{Conv1d, StateDict, load_safetensors_with_device};
use crate::{Error, Result};
use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Shape, Tensor};
use rayon::prelude::*;

pub struct BigVGAN {
    device: Device,
    conv_pre: Conv1d,
    stages: Vec<Stage>,
    activation_post: Activation,
    conv_post: Conv1d,
}

struct Stage {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    blocks: Vec<ResidualBlock>,
}

struct ResidualBlock {
    layers: Vec<(Activation, Conv1d, Activation, Conv1d)>,
}

// SnakeBeta operates at twice the input rate. The checkpoint supplies
// separate 12-tap filters for interpolation and decimation.
struct Activation {
    up: Tensor,
    down: Tensor,
    alpha: Tensor,
    inverse_beta: Tensor,
}

fn replicate(x: &Tensor, left: usize, right: usize) -> Result<Tensor> {
    let (b, c, n) = x.dims3()?;
    let first = x.narrow(2, 0, 1)?.broadcast_as((b, c, left))?;
    let last = x.narrow(2, n - 1, 1)?.broadcast_as((b, c, right))?;
    Ok(Tensor::cat(&[&first, x, &last], 2)?)
}

impl Activation {
    fn load(s: &StateDict, key: &str) -> Result<Self> {
        let param = |name: &str| {
            s.get(&format!("{key}.act.{name}"))?
                .exp()?
                .reshape((1, (), 1))
                .map_err(Error::from)
        };
        Ok(Self {
            up: s.get(&format!("{key}.upsample.filter"))?.clone(),
            down: s.get(&format!("{key}.downsample.lowpass.filter"))?.clone(),
            alpha: param("alpha")?,
            inverse_beta: (param("beta")? + 1e-9)?.recip()?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, n) = x.dims3()?;
        if n == 0
            || !x.is_contiguous()
            || x.dtype() != DType::F32
            || self.up.dims() != [1, 1, 12]
            || self.down.dims() != [1, 1, 12]
            || self.alpha.dims() != [1, c, 1]
            || self.inverse_beta.dims() != [1, c, 1]
        {
            return self.filtered_snake(x);
        }
        if x.device().is_cpu() {
            return Ok(x.apply_op1_no_bwd(self)?);
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            return Ok(super::flow_cuda::snake(
                x,
                &self.up,
                &self.down,
                &self.alpha,
                &self.inverse_beta,
            )?);
        }
        self.filtered_snake(x)
    }

    fn filtered_snake(&self, x: &Tensor) -> Result<Tensor> {
        // Folding channels into the batch applies the same FIR to each
        // channel independently, without expanding the filter bank.
        let (b, c, n) = x.dims3()?;
        let flat = x.reshape((b * c, 1, n))?;
        let padded = replicate(&flat, 5, 5)?.contiguous()?;
        // Trim the 5 replicated samples (10 after interpolation) and
        // the 5 samples of filter delay on each side.
        let x = padded
            .conv_transpose1d(&self.up, 0, 0, 2, 1, 1)?
            .narrow(2, 15, 2 * n)?
            .affine(2., 0.)?
            .reshape((b, c, n * 2))?;
        let periodic = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        let x = x.add(&periodic.broadcast_mul(&self.inverse_beta)?)?;
        let flat = x.reshape((b * c, 1, n * 2))?;
        Ok(replicate(&flat, 5, 6)?
            .conv1d(&self.down, 0, 2, 1, 1)?
            .reshape((b, c, n))?)
    }
}

impl CustomOp1 for Activation {
    fn name(&self) -> &'static str {
        "bigvgan-filtered-snake"
    }

    fn cpu_fwd(
        &self,
        input: &CpuStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let (_, c, n) = layout.shape().dims3()?;
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("BigVGAN requires contiguous channels")
        };
        let samples = &input.as_slice::<f32>()?[start..end];
        let up = self.up.flatten_all()?.to_vec1::<f32>()?;
        let down = self.down.flatten_all()?.to_vec1::<f32>()?;
        let alpha = self.alpha.flatten_all()?.to_vec1::<f32>()?;
        let inverse_beta = self.inverse_beta.flatten_all()?.to_vec1::<f32>()?;
        let mut output = vec![0.; samples.len()];
        output
            .par_chunks_mut(n)
            .zip(samples.par_chunks(n))
            .enumerate()
            .for_each_init(
                || (vec![0.; n + 6], vec![0.; 2 * n + 11]),
                |(padded, filtered), (row, (dst, src))| {
                    // A stride-two transposed FIR uses alternate taps for even
                    // and odd samples. The two windows overlap by five samples.
                    padded[..3].fill(src[0]);
                    padded[3..n + 3].copy_from_slice(src);
                    padded[n + 3..].fill(src[n - 1]);
                    let snake =
                        |x: f32| x + (x * alpha[row % c]).sin().powi(2) * inverse_beta[row % c];
                    let (pairs, _) = filtered[5..2 * n + 5].as_chunks_mut::<2>();
                    for (w, pair) in padded.windows(7).zip(pairs) {
                        let mut even = 0.;
                        let mut odd = 0.;
                        for i in 0..6 {
                            even += w[5 - i] * up[2 * i + 1];
                            odd += w[6 - i] * up[2 * i];
                        }
                        pair[0] = snake(2. * even);
                        pair[1] = snake(2. * odd);
                    }
                    let (first, last) = (filtered[5], filtered[2 * n + 4]);
                    filtered[..5].fill(first);
                    filtered[2 * n + 5..].fill(last);
                    for (out, w) in dst.iter_mut().zip(filtered.windows(12).step_by(2)) {
                        *out = (0..12).map(|i| w[i] * down[i]).sum();
                    }
                },
            );
        Ok((CpuStorage::F32(output), layout.shape().clone()))
    }
}

fn convolution(s: &StateDict, key: &str, dilation: usize) -> Result<Conv1d> {
    let conv = s.get_conv1d_weight_norm(key)?;
    Ok(Conv1d::new(
        conv.get_weight()?,
        conv.bias,
        1,
        conv.padding * dilation,
        dilation,
    ))
}

impl ResidualBlock {
    fn load(s: &StateDict, index: usize) -> Result<Self> {
        let prefix = format!("resblocks.{index}");
        let mut layers = Vec::new();
        for (j, dilation) in [1, 3, 5].into_iter().enumerate() {
            layers.push((
                Activation::load(s, &format!("{prefix}.activations.{}", 2 * j))?,
                convolution(s, &format!("{prefix}.convs1.{j}"), dilation)?,
                Activation::load(s, &format!("{prefix}.activations.{}", 2 * j + 1))?,
                convolution(s, &format!("{prefix}.convs2.{j}"), 1)?,
            ));
        }
        Ok(Self { layers })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut x = input.clone();
        for (a1, c1, a2, c2) in &self.layers {
            let h = c1.forward(&a1.forward(&x)?)?;
            x = x.add(&c2.forward(&a2.forward(&h)?)?)?;
        }
        Ok(x)
    }
}

impl BigVGAN {
    pub fn load(path: &str) -> Result<Self> {
        Self::load_with_device(path, &Device::Cpu)
    }

    pub fn load_with_device(path: &str, device: &Device) -> Result<Self> {
        let weights = StateDict::new(load_safetensors_with_device(path, device)?);
        Self::from_state_dict(&weights, device)
    }

    pub(crate) fn from_state_dict(s: &StateDict, device: &Device) -> Result<Self> {
        let mut stages = Vec::new();
        for (i, stride) in [4, 4, 2, 2, 2, 2].into_iter().enumerate() {
            let key = format!("ups.{i}.0");
            let weight = s.get_conv1d_weight_norm(&key)?.get_weight()?;
            let bias = s.get(&format!("{key}.bias"))?.reshape((1, (), 1))?;
            if weight.dim(2)? != 2 * stride || weight.dim(1)? != bias.dim(1)? {
                return Err(Error::ModelLoadError(format!(
                    "invalid BigVGAN {key} shape"
                )));
            }
            let blocks = (0..3)
                .map(|j| ResidualBlock::load(s, i * 3 + j))
                .collect::<Result<_>>()?;
            stages.push(Stage {
                weight,
                bias,
                stride,
                blocks,
            });
        }
        Ok(Self {
            device: device.clone(),
            conv_pre: convolution(s, "conv_pre", 1)?,
            stages,
            activation_post: Activation::load(s, "activation_post")?,
            conv_post: convolution(s, "conv_post", 1)?,
        })
    }

    /// Convert [batch, 100, frames] mel spectra to flattened mono samples.
    pub fn generate(&self, mel_spec: &Tensor) -> Result<Vec<f32>> {
        self.generate_cancellable(mel_spec, None)
    }

    pub(crate) fn generate_cancellable(
        &self,
        mel_spec: &Tensor,
        cancel: Option<&crate::CancelToken>,
    ) -> Result<Vec<f32>> {
        if !matches!(mel_spec.dims(), [b, 100, n] if *b > 0 && *n > 0) {
            return Err(Error::InferenceError(format!(
                "Expected BigVGAN input [batch, 100, frames], got {:?}",
                mel_spec.dims()
            )));
        }
        let mut x = self.conv_pre.forward(mel_spec)?;
        for stage in &self.stages {
            crate::check_cancelled(cancel)?;
            x = conv_transpose1d(&x, &stage.weight, stage.stride / 2, stage.stride)?
                .broadcast_add(&stage.bias)?;
            let mut sum = stage.blocks[0].forward(&x)?;
            for block in &stage.blocks[1..] {
                sum = sum.add(&block.forward(&x)?)?;
            }
            x = sum.affine(1. / 3., 0.)?;
        }
        let out = self.conv_post.forward(&self.activation_post.forward(&x)?)?;
        Ok(out.clamp(-1f32, 1f32)?.flatten_all()?.to_vec1()?)
    }

    pub fn sampling_rate(&self) -> u32 {
        24_000
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl crate::models::Model for BigVGAN {
    fn load(path: &str) -> Result<Self> {
        Self::load(path)
    }

    fn device(&self) -> &str {
        match self.device {
            Device::Cpu => "cpu",
            Device::Cuda(_) => "cuda",
            Device::Metal(_) => "mps",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_snake_preserves_time_and_separates_channels() -> Result<()> {
        check_filtered_snake(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn filtered_snake_cuda_handles_replicated_channels() -> Result<()> {
        check_filtered_snake(&Device::new_cuda(0)?)
    }

    fn check_filtered_snake(d: &Device) -> Result<()> {
        let mut taps = [0f32; 12];
        taps[5..7].fill(0.5);
        let filter = Tensor::new(&taps, d)?.reshape((1, 1, 12))?;
        let act = Activation {
            up: filter.clone(),
            down: filter,
            alpha: Tensor::new(&[1f32, 2.], d)?.reshape((1, 2, 1))?,
            inverse_beta: Tensor::new(&[0.5f32, 1.], d)?.reshape((1, 2, 1))?,
        };
        let values = [-0.5f32, 0., 0.7, 0.5, 1., 1.1];
        let x = Tensor::new(&values, d)?.reshape((1, 2, 3))?;
        let y = act.forward(&x)?;
        assert_eq!(y.dims(), x.dims());
        for (i, v) in y.flatten_all()?.to_vec1::<f32>()?.into_iter().enumerate() {
            let a = if i < 3 { 1. } else { 2. };
            let expected = values[i] + a * 0.5 * (a * values[i]).sin().powi(2);
            assert!((v - expected).abs() < 1e-6);
        }
        // Asymmetric filters expose swapped phases and incorrect endpoint replication.
        let up = Tensor::arange(-3f32, 9., d)?
            .reshape((1, 1, 12))?
            .affine(0.03, 0.)?;
        let down = Tensor::arange(-5f32, 7., d)?
            .reshape((1, 1, 12))?
            .affine(0.05, 0.)?;
        let act = Activation { up, down, ..act };
        for n in [1, 2, 7, 127, 128, 129, 521] {
            let x = Tensor::arange(0f32, (4 * n) as f32, d)?
                .sin()?
                .reshape((2, 2, n))?;
            let diff = (act.forward(&x)? - act.filtered_snake(&x)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-6, "length {n}: {diff}");
        }
        Ok(())
    }
}
