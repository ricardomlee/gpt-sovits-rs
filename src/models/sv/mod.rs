//! Pure-Candle ERes2NetV2 speaker-verification extractor (`v2Pro` SV embedding).
//!
//! Implements `ERes2NetV2(baseWidth=24, scale=4, expansion=4).forward3(feat)` matching
//! upstream `RVC-Boss/GPT-SoVITS` (`GPT_SoVITS/sv.py` + `GPT_SoVITS/eres2net/`).
//! Given a reference WAV recording, extracts the `[1, 20480]` F32 speaker embedding
//! consumed by v2Pro SoVITS `sv_emb`.

mod fbank;

use crate::utils::{StateDict, load_safetensors_with_device};
use crate::{AudioBuffer, Error, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, ops::silu};
use std::path::Path;
use std::sync::Arc;

const BN_EPS: f64 = 1e-5;
const NUM_BLOCKS: [usize; 4] = [3, 4, 6, 3];
const SCALE: usize = 4;

fn device_str(dev: &Device) -> &'static str {
    match dev {
        Device::Cpu => "cpu",
        Device::Cuda(_) => "cuda",
        Device::Metal(_) => "mps",
    }
}

/// Upstream `ERes2NetV2.py` overrides `ReLU` as `nn.Hardtanh(0, 20)` inside blocks.
fn hardtanh_0_20(x: &Tensor) -> Result<Tensor> {
    Ok(x.clamp(0.0f32, 20.0f32)?)
}

/// Inference-only `BatchNorm2d` precomputed as channel-wise affine `x * scale + shift`.
struct BatchNorm2d {
    scale: Tensor, // [1, C, 1, 1]
    shift: Tensor, // [1, C, 1, 1]
}

impl BatchNorm2d {
    fn load(sd: &StateDict, prefix: &str) -> Result<Self> {
        let weight = sd.get(&format!("{prefix}.weight"))?.to_dtype(DType::F32)?;
        let bias = sd.get(&format!("{prefix}.bias"))?.to_dtype(DType::F32)?;
        let mean = sd
            .get(&format!("{prefix}.running_mean"))?
            .to_dtype(DType::F32)?;
        let var = sd
            .get(&format!("{prefix}.running_var"))?
            .to_dtype(DType::F32)?;
        let channels = weight.dim(0)?;
        let inv_std = (var + BN_EPS)?.sqrt()?.recip()?;
        let scale_1d = (weight * inv_std)?;
        let shift_1d = (bias - (mean * &scale_1d)?)?;
        Ok(Self {
            scale: scale_1d.reshape((1, channels, 1, 1))?,
            shift: shift_1d.reshape((1, channels, 1, 1))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?)
    }
}

fn load_conv2d(
    sd: &StateDict,
    weight_key: &str,
    bias_key: Option<&str>,
    padding: usize,
    stride: usize,
) -> Result<Conv2d> {
    let weight = sd.get(weight_key)?.to_dtype(DType::F32)?;
    let bias = match bias_key {
        Some(key) => Some(sd.get(key)?.to_dtype(DType::F32)?),
        None => None,
    };
    Ok(Conv2d::new(
        weight,
        bias,
        Conv2dConfig {
            padding,
            stride,
            ..Default::default()
        },
    ))
}

/// Attentive Feature Fusion (`GPT_SoVITS/eres2net/fusion.py::AFF`).
struct Aff {
    conv1: Conv2d,
    bn1: BatchNorm2d,
    conv2: Conv2d,
    bn2: BatchNorm2d,
}

impl Aff {
    fn load(sd: &StateDict, prefix: &str) -> Result<Self> {
        let att = format!("{prefix}.local_att");
        Ok(Self {
            conv1: load_conv2d(
                sd,
                &format!("{att}.0.weight"),
                Some(&format!("{att}.0.bias")),
                0,
                1,
            )?,
            bn1: BatchNorm2d::load(sd, &format!("{att}.1"))?,
            conv2: load_conv2d(
                sd,
                &format!("{att}.3.weight"),
                Some(&format!("{att}.3.bias")),
                0,
                1,
            )?,
            bn2: BatchNorm2d::load(sd, &format!("{att}.4"))?,
        })
    }

    fn forward(&self, x: &Tensor, ds_y: &Tensor) -> Result<Tensor> {
        let xa = Tensor::cat(&[x, ds_y], 1)?;
        let h = silu(&self.bn1.forward(&self.conv1.forward(&xa)?)?)?;
        let x_att = self.bn2.forward(&self.conv2.forward(&h)?)?;
        let x_att = x_att.tanh()?.affine(1.0, 1.0)?; // 1.0 + tanh(x_att)
        let complement = x_att.affine(-1.0, 2.0)?; // 2.0 - x_att
        Ok(((x * &x_att)? + (ds_y * complement)?)?)
    }
}

struct Shortcut {
    conv: Conv2d,
    bn: BatchNorm2d,
}

impl Shortcut {
    fn load(sd: &StateDict, prefix: &str, stride: usize) -> Result<Self> {
        Ok(Self {
            conv: load_conv2d(sd, &format!("{prefix}.0.weight"), None, 0, stride)?,
            bn: BatchNorm2d::load(sd, &format!("{prefix}.1"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.bn.forward(&self.conv.forward(x)?)
    }
}

/// Residual block used across stages 1–4 (`BasicBlockERes2NetV2` / `BasicBlockERes2NetV2AFF`).
struct BasicBlock {
    conv1: Conv2d,
    bn1: BatchNorm2d,
    convs: Vec<Conv2d>,
    bns: Vec<BatchNorm2d>,
    fuse_models: Vec<Aff>,
    conv3: Conv2d,
    bn3: BatchNorm2d,
    shortcut: Option<Shortcut>,
    width: usize,
}

impl BasicBlock {
    fn load(sd: &StateDict, prefix: &str, stride: usize, use_aff: bool) -> Result<Self> {
        let conv1 = load_conv2d(sd, &format!("{prefix}.conv1.weight"), None, 0, stride)?;
        let bn1 = BatchNorm2d::load(sd, &format!("{prefix}.bn1"))?;
        let total_width = conv1.weight().dim(0)?;
        if total_width % SCALE != 0 {
            return Err(Error::ModelLoadError(format!(
                "ERes2NetV2 block {prefix}.conv1 out_channels ({total_width}) is not divisible by scale={SCALE}"
            )));
        }
        let width = total_width / SCALE;

        let mut convs = Vec::with_capacity(SCALE);
        let mut bns = Vec::with_capacity(SCALE);
        for i in 0..SCALE {
            convs.push(load_conv2d(
                sd,
                &format!("{prefix}.convs.{i}.weight"),
                None,
                1,
                1,
            )?);
            bns.push(BatchNorm2d::load(sd, &format!("{prefix}.bns.{i}"))?);
        }

        let mut fuse_models = Vec::new();
        if use_aff {
            fuse_models.reserve(SCALE - 1);
            for j in 0..(SCALE - 1) {
                fuse_models.push(Aff::load(sd, &format!("{prefix}.fuse_models.{j}"))?);
            }
        }

        let conv3 = load_conv2d(sd, &format!("{prefix}.conv3.weight"), None, 0, 1)?;
        let bn3 = BatchNorm2d::load(sd, &format!("{prefix}.bn3"))?;

        let shortcut_prefix = format!("{prefix}.shortcut");
        let shortcut = if sd.contains(&format!("{shortcut_prefix}.0.weight")) {
            Some(Shortcut::load(sd, &shortcut_prefix, stride)?)
        } else {
            None
        };

        Ok(Self {
            conv1,
            bn1,
            convs,
            bns,
            fuse_models,
            conv3,
            bn3,
            shortcut,
            width,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let out = hardtanh_0_20(&self.bn1.forward(&self.conv1.forward(x)?)?)?;

        let mut parts = Vec::with_capacity(SCALE);
        let mut prev_sp: Option<Tensor> = None;
        for i in 0..SCALE {
            let chunk = out.narrow(1, i * self.width, self.width)?;
            let sp_in = match (&prev_sp, i) {
                (None, _) => chunk.contiguous()?,
                (Some(prev), idx) if !self.fuse_models.is_empty() => {
                    self.fuse_models[idx - 1].forward(prev, &chunk)?
                }
                (Some(prev), _) => (prev + chunk)?,
            };
            let sp = hardtanh_0_20(&self.bns[i].forward(&self.convs[i].forward(&sp_in)?)?)?;
            parts.push(sp.clone());
            prev_sp = Some(sp);
        }

        let out = Tensor::cat(&parts, 1)?;
        let out = self.bn3.forward(&self.conv3.forward(&out)?)?;
        let residual = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        hardtanh_0_20(&(out + residual)?)
    }
}

/// Core `ERes2NetV2` (`forward3`) neural network.
pub struct ERes2NetV2 {
    conv1: Conv2d,
    bn1: BatchNorm2d,
    layer1: Vec<BasicBlock>,
    layer2: Vec<BasicBlock>,
    layer3: Vec<BasicBlock>,
    layer4: Vec<BasicBlock>,
    layer3_ds: Conv2d,
    fuse34: Aff,
}

impl ERes2NetV2 {
    pub fn from_state_dict(sd: &StateDict) -> Result<Self> {
        let conv1 = load_conv2d(sd, "conv1.weight", None, 1, 1)?;
        let bn1 = BatchNorm2d::load(sd, "bn1")?;

        let layer1 = load_stage(sd, "layer1", NUM_BLOCKS[0], 1, false)?;
        let layer2 = load_stage(sd, "layer2", NUM_BLOCKS[1], 2, false)?;
        let layer3 = load_stage(sd, "layer3", NUM_BLOCKS[2], 2, true)?;
        let layer4 = load_stage(sd, "layer4", NUM_BLOCKS[3], 2, true)?;

        let layer3_ds = load_conv2d(sd, "layer3_ds.weight", None, 1, 2)?;
        let fuse34 = Aff::load(sd, "fuse34")?;

        Ok(Self {
            conv1,
            bn1,
            layer1,
            layer2,
            layer3,
            layer4,
            layer3_ds,
            fuse34,
        })
    }

    /// Run `ERes2NetV2.forward3` on Kaldi FBank features `[B, T, 80]`.
    /// Returns `[B, 20480]` F32 speaker embeddings.
    pub fn forward3(&self, feat: &Tensor) -> Result<Tensor> {
        let x = feat.transpose(1, 2)?.unsqueeze(1)?.contiguous()?; // [B, 1, 80, T]
        // Stem intentionally uses standard ReLU matching `ERes2NetV2.py::forward3`.
        let out = self.bn1.forward(&self.conv1.forward(&x)?)?.relu()?;
        let out1 = forward_stage(&self.layer1, &out)?;
        let out2 = forward_stage(&self.layer2, &out1)?;
        let out3 = forward_stage(&self.layer3, &out2)?;
        let out4 = forward_stage(&self.layer4, &out3)?;
        let out3_ds = self.layer3_ds.forward(&out3)?;
        let fuse_out34 = self.fuse34.forward(&out4, &out3_ds)?; // [B, 2048, 10, T']
        Ok(fuse_out34.flatten(1, 2)?.mean(2)?)
    }
}

fn load_stage(
    sd: &StateDict,
    name: &str,
    blocks: usize,
    first_stride: usize,
    use_aff: bool,
) -> Result<Vec<BasicBlock>> {
    let mut stage = Vec::with_capacity(blocks);
    for idx in 0..blocks {
        let stride = if idx == 0 { first_stride } else { 1 };
        stage.push(BasicBlock::load(
            sd,
            &format!("{name}.{idx}"),
            stride,
            use_aff,
        )?);
    }
    Ok(stage)
}

fn forward_stage(blocks: &[BasicBlock], input: &Tensor) -> Result<Tensor> {
    let mut x = input.clone();
    for block in blocks {
        x = block.forward(&x)?;
    }
    Ok(x)
}

/// Speaker-verification extractor wrapping [`ERes2NetV2`] behind `Arc` for cheap sharing.
#[derive(Clone)]
pub struct SvModel {
    model: Arc<ERes2NetV2>,
    device: &'static str,
    candle_device: Device,
}

impl SvModel {
    pub fn load(path: &str) -> Result<Self> {
        Self::load_with_device(path, &Device::Cpu)
    }

    pub fn load_with_device(path: &str, device: &Device) -> Result<Self> {
        let weights = load_safetensors_with_device(path, device)?;
        let sd = StateDict::new(weights);
        let model = ERes2NetV2::from_state_dict(&sd)?;
        Ok(Self {
            model: Arc::new(model),
            device: device_str(device),
            candle_device: device.clone(),
        })
    }

    /// Extract `[1, 20480]` F32 speaker embedding directly from a reference WAV file.
    pub fn extract<P: AsRef<Path>>(&self, audio_path: P) -> Result<Tensor> {
        let samples_16k = load_audio_16k(audio_path)?;
        self.extract_from_samples(&samples_16k)
    }

    /// Extract `[1, 20480]` F32 speaker embedding from mono 16 kHz audio samples.
    pub fn extract_from_samples(&self, samples_16k: &[f32]) -> Result<Tensor> {
        let (fbank_data, num_frames) = fbank::extract_kaldi_fbank_16k(samples_16k)?;
        let feat = Tensor::from_vec(
            fbank_data,
            (1, num_frames, fbank::NUM_MEL_BINS),
            &self.candle_device,
        )?;
        self.model.forward3(&feat)
    }

    pub fn device(&self) -> &str {
        self.device
    }
}

impl crate::models::Model for SvModel {
    fn load(path: &str) -> Result<Self> {
        Self::load(path)
    }

    fn device(&self) -> &str {
        self.device
    }
}

fn load_audio_16k<P: AsRef<Path>>(path: P) -> Result<Vec<f32>> {
    let audio = AudioBuffer::load(path)?;
    if audio.is_empty() {
        return Err(Error::AudioError(
            "Reference audio must contain samples".into(),
        ));
    }
    let channels = audio.channels as usize;
    let mut samples: Vec<f32> = if channels > 1 {
        audio
            .samples
            .chunks_exact(channels)
            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        audio.samples
    };

    // Match upstream `TTS.py::_get_ref_spec`: scale down float peaks > 1.0 by min(2, max).
    let max_abs = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if max_abs > 1.0 {
        let scale = 1.0 / max_abs.min(2.0);
        for s in &mut samples {
            *s *= scale;
        }
    }

    if audio.sample_rate != fbank::SAMPLE_RATE {
        Ok(resample_sinc_hann(
            &samples,
            audio.sample_rate,
            fbank::SAMPLE_RATE,
        ))
    } else {
        Ok(samples)
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Polyphase Hann-windowed sinc resampler matching `torchaudio.transforms.Resample`
/// (`lowpass_filter_width=6`, `rolloff=0.99`, `resampling_method="sinc_interp_hann"`).
///
/// Upstream GPT-SoVITS uses `torchaudio.transforms.Resample` for both v2Pro SV training
/// (`2-get-sv.py`) and inference (`TTS.py`). Matching its 0.99 Nyquist rolloff preserves
/// the 7–8 kHz Kaldi FBank bins that `ERes2NetV2` depends on.
fn resample_sinc_hann(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == to_rate {
        return samples.to_vec();
    }

    const LOWPASS_FILTER_WIDTH: f64 = 6.0;
    const ROLLOFF: f64 = 0.99;

    let g = gcd(from_rate as u64, to_rate as u64);
    let orig = (from_rate as u64 / g) as usize;
    let new = (to_rate as u64 / g) as usize;
    let orig_f = orig as f64;
    let new_f = new as f64;

    let base_freq = (orig.min(new) as f64) * ROLLOFF;
    let width = (LOWPASS_FILTER_WIDTH * orig_f / base_freq).ceil() as isize;
    let scale = base_freq / orig_f;
    let min_u = -width;
    let max_u = width + orig as isize - 1;

    // Precompute the compact non-zero FIR taps for each output phase in 0..new.
    let mut phase_kernels: Vec<(isize, Vec<f32>)> = Vec::with_capacity(new);
    for phase in 0..new {
        let center = (phase as f64 / new_f) * orig_f;
        let radius = LOWPASS_FILTER_WIDTH * orig_f / base_freq;
        let u_start = ((center - radius).floor() as isize).max(min_u);
        let u_end = ((center + radius).ceil() as isize).min(max_u);
        let mut weights = Vec::with_capacity((u_end - u_start + 1).max(0) as usize);
        for u in u_start..=u_end {
            let t = (u as f64 / orig_f - phase as f64 / new_f) * base_freq;
            if t.abs() >= LOWPASS_FILTER_WIDTH {
                weights.push(0.0);
                continue;
            }
            let window = (t * std::f64::consts::FRAC_PI_2 / LOWPASS_FILTER_WIDTH)
                .cos()
                .powi(2);
            let tp = t * std::f64::consts::PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            weights.push((sinc * window * scale) as f32);
        }
        phase_kernels.push((u_start, weights));
    }

    let target_len = (samples.len() as u128 * new as u128).div_ceil(orig as u128) as usize;
    let mut output = vec![0.0f32; target_len];
    let n_in = samples.len() as isize;

    for (j, slot) in output.iter_mut().enumerate() {
        let block = j / new;
        let phase = j % new;
        let base_i = (block * orig) as isize;
        let (u_start, ref weights) = phase_kernels[phase];
        let mut acc = 0.0f32;
        for (offset, &w) in weights.iter().enumerate() {
            let idx = base_i + u_start + offset as isize;
            if idx >= 0 && idx < n_in {
                acc += samples[idx as usize] * w;
            }
        }
        *slot = acc;
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn insert_bn(map: &mut HashMap<String, Tensor>, prefix: &str, c: usize) {
        map.insert(
            format!("{prefix}.weight"),
            Tensor::ones(c, DType::F32, &Device::Cpu).unwrap(),
        );
        map.insert(
            format!("{prefix}.bias"),
            Tensor::zeros(c, DType::F32, &Device::Cpu).unwrap(),
        );
        map.insert(
            format!("{prefix}.running_mean"),
            Tensor::zeros(c, DType::F32, &Device::Cpu).unwrap(),
        );
        map.insert(
            format!("{prefix}.running_var"),
            Tensor::ones(c, DType::F32, &Device::Cpu).unwrap(),
        );
    }

    fn insert_conv(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        with_bias: bool,
    ) {
        let w = Tensor::full(0.01f32, (out_c, in_c, k, k), &Device::Cpu).unwrap();
        map.insert(format!("{prefix}.weight"), w);
        if with_bias {
            map.insert(
                format!("{prefix}.bias"),
                Tensor::zeros(out_c, DType::F32, &Device::Cpu).unwrap(),
            );
        }
    }

    fn insert_aff(map: &mut HashMap<String, Tensor>, prefix: &str, c: usize) {
        let inter = c / 4;
        insert_conv(map, &format!("{prefix}.local_att.0"), inter, c * 2, 1, true);
        insert_bn(map, &format!("{prefix}.local_att.1"), inter);
        insert_conv(map, &format!("{prefix}.local_att.3"), c, inter, 1, true);
        insert_bn(map, &format!("{prefix}.local_att.4"), c);
    }

    #[test]
    fn aff_block_preserves_shape_and_weights() {
        let mut map = HashMap::new();
        insert_aff(&mut map, "aff", 8);
        let sd = StateDict::new(map);
        let aff = Aff::load(&sd, "aff").unwrap();
        let x = Tensor::ones((1, 8, 4, 5), DType::F32, &Device::Cpu).unwrap();
        let y = Tensor::full(2.0f32, (1, 8, 4, 5), &Device::Cpu).unwrap();
        let out = aff.forward(&x, &y).unwrap();
        assert_eq!(out.dims(), &[1, 8, 4, 5]);
        let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn hardtanh_clamps_to_zero_and_twenty() {
        let x = Tensor::from_vec(vec![-5.0f32, 0.0, 12.5, 25.0], 4, &Device::Cpu).unwrap();
        let y = hardtanh_0_20(&x).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(y, vec![0.0, 0.0, 12.5, 20.0]);
    }

    #[test]
    fn basic_block_plain_and_aff_produce_expected_shapes() {
        for use_aff in [false, true] {
            let mut map = HashMap::new();
            let in_c = 16;
            let width = 4;
            let out_c = 32;
            insert_conv(&mut map, "blk.conv1", width * SCALE, in_c, 1, false);
            insert_bn(&mut map, "blk.bn1", width * SCALE);
            for i in 0..SCALE {
                insert_conv(&mut map, &format!("blk.convs.{i}"), width, width, 3, false);
                insert_bn(&mut map, &format!("blk.bns.{i}"), width);
            }
            if use_aff {
                for j in 0..(SCALE - 1) {
                    insert_aff(&mut map, &format!("blk.fuse_models.{j}"), width);
                }
            }
            insert_conv(&mut map, "blk.conv3", out_c, width * SCALE, 1, false);
            insert_bn(&mut map, "blk.bn3", out_c);
            insert_conv(&mut map, "blk.shortcut.0", out_c, in_c, 1, false);
            insert_bn(&mut map, "blk.shortcut.1", out_c);

            let sd = StateDict::new(map);
            let block = BasicBlock::load(&sd, "blk", 2, use_aff).unwrap();
            let x = Tensor::ones((1, in_c, 10, 15), DType::F32, &Device::Cpu).unwrap();
            let out = block.forward(&x).unwrap();
            assert_eq!(out.dims(), &[1, out_c, 5, 8]);
        }
    }

    #[test]
    fn resample_sinc_hann_preserves_length_and_dc() {
        // 32 kHz -> 16 kHz halves length cleanly and preserves constant signal in the interior.
        let input = vec![0.5f32; 3200];
        let out = resample_sinc_hann(&input, 32_000, 16_000);
        assert_eq!(out.len(), 1600);
        // torchaudio's unnormalized 6-lobe Hann-sinc kernel has DC gain ~1.00046.
        for &val in &out[64..out.len() - 64] {
            assert!((val - 0.5).abs() < 1e-3, "expected ~0.5, got {val}");
        }
        // 44.1 kHz -> 16 kHz matches torchaudio ceil(160 * N / 441).
        let out_44k = resample_sinc_hann(&vec![0.0f32; 220_500], 44_100, 16_000);
        assert_eq!(out_44k.len(), 80_000);
    }

    #[test]
    #[ignore = "requires local models/sv/sv.safetensors and ground-truth voices/*/ref_sv.safetensors"]
    fn real_sv_model_matches_python_reference_embeddings() {
        let model_path = Path::new("models/sv/sv.safetensors");
        if !model_path.is_file() {
            panic!("missing {}", model_path.display());
        }

        let devices: Vec<(&str, Device)> = {
            #[allow(unused_mut)]
            let mut list = vec![("cpu", Device::Cpu)];
            #[cfg(feature = "cuda")]
            if let Ok(cuda) = Device::new_cuda(0) {
                list.push(("cuda", cuda));
            }
            list
        };

        let samples = [
            (
                "Carol",
                "voices/Carol/ref.wav",
                "voices/Carol/ref_sv.safetensors",
                0.99,
            ),
            (
                "sun",
                "voices/sun/ref.wav",
                "voices/sun/ref_sv.safetensors",
                0.999,
            ),
            (
                "taoyin",
                "voices/taoyin/ref.wav",
                "voices/taoyin/ref-sv.safetensors",
                0.9999,
            ),
        ];

        for (dev_name, device) in devices {
            let t0 = std::time::Instant::now();
            let sv = SvModel::load_with_device(model_path.to_str().unwrap(), &device).unwrap();
            let load_ms = t0.elapsed().as_millis();
            eprintln!("[sv parity] loaded on {dev_name} in {load_ms}ms");

            for (name, wav_path, ref_path, min_cos) in samples {
                if !Path::new(wav_path).is_file() || !Path::new(ref_path).is_file() {
                    continue;
                }
                let t1 = std::time::Instant::now();
                let got = sv.extract(wav_path).unwrap();
                let ext_ms = t1.elapsed().as_millis();
                assert_eq!(got.dims(), &[1, 20480]);

                let got_vec = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let ref_weights = load_safetensors_with_device(ref_path, &Device::Cpu).unwrap();
                let ref_tensor = ref_weights.get("sv_embedding").unwrap();
                let ref_vec = ref_tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert_eq!(got_vec.len(), ref_vec.len());

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut max_abs = 0.0f32;
                let mut sq_err = 0.0f64;
                for (&a, &b) in got_vec.iter().zip(ref_vec.iter()) {
                    dot += a as f64 * b as f64;
                    na += a as f64 * a as f64;
                    nb += b as f64 * b as f64;
                    let d = (a - b).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    sq_err += (a as f64 - b as f64).powi(2);
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                let rmse = (sq_err / got_vec.len() as f64).sqrt();
                eprintln!(
                    "[sv parity] {dev_name}/{name}: {ext_ms}ms cos={cos:.6} rmse={rmse:.6} max_abs={max_abs:.6}"
                );
                assert!(
                    cos > min_cos,
                    "{dev_name}/{name} cosine similarity too low: {cos} (min {min_cos})"
                );
            }
        }
    }
}
