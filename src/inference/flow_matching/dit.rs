//! Batch size one with no padded rows. DiT hidden states are [time, channels].
use crate::{Result, utils::StateDict};
use candle_core::{DType, Tensor};
use candle_nn::{ops, rotary_emb};

pub(super) fn conv(s: &StateDict, name: &str, x: &Tensor, groups: usize) -> Result<Tensor> {
    let w = s.get(&format!("{name}.weight"))?;
    let b = s.get(&format!("{name}.bias"))?;
    let out = x.contiguous()?.conv1d(w, w.dim(2)? / 2, 1, 1, groups)?;
    Ok(out.broadcast_add(&b.reshape((1, (), 1))?)?)
}

fn sequence_conv(s: &StateDict, key: &str, x: &Tensor, groups: usize) -> Result<Tensor> {
    let y = conv(s, key, &x.t()?.unsqueeze(0)?, groups)?;
    Ok(y.squeeze(0)?.t()?.contiguous()?)
}

fn linear(s: &StateDict, name: &str, x: &Tensor) -> Result<Tensor> {
    s.get_linear(&format!("cfm.estimator.{name}"))?.forward(x)
}

fn embed_text(s: &StateDict, features: &Tensor) -> Result<Tensor> {
    let n = features.dim(0)?;
    let d = features.device();
    let positions = Tensor::arange(0u32, n as u32, d)?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?;
    let freqs: Vec<_> = (0..256)
        .map(|i| 1f32 / 10000f32.powf(i as f32 / 256.))
        .collect();
    let phase = positions.broadcast_mul(&Tensor::new(freqs.as_slice(), d)?)?;
    let mut x = features.add(&Tensor::cat(&[phase.cos()?, phase.sin()?], 1)?)?;
    for i in 0..4 {
        let key = format!("text_embed.text_blocks.{i}");
        let prefix = format!("cfm.estimator.{key}");
        let y = sequence_conv(s, &format!("{prefix}.dwconv"), &x, 512)?;
        let y = ops::layer_norm(
            &y,
            s.get(&format!("{prefix}.norm.weight"))?,
            s.get(&format!("{prefix}.norm.bias"))?,
            1e-6,
        )?;
        let y = linear(s, &format!("{key}.pwconv1"), &y)?.gelu_erf()?;
        let magnitude = y.sqr()?.sum_keepdim(0)?.sqrt()?;
        let ratio = magnitude.broadcast_div(&(magnitude.mean_keepdim(1)? + 1e-6)?)?;
        let gamma = s.get(&format!("{prefix}.grn.gamma"))?.flatten_all()?;
        let beta = s.get(&format!("{prefix}.grn.beta"))?.flatten_all()?;
        let y = y
            .broadcast_mul(&ratio)?
            .broadcast_mul(&gamma)?
            .broadcast_add(&beta)?
            .add(&y)?;
        x = x.add(&linear(s, &format!("{key}.pwconv2"), &y)?)?;
    }
    Ok(x)
}

pub(super) struct Condition {
    text: Tensor,
    prompt: Tensor,
    cos: Tensor,
    sin: Tensor,
}
impl Condition {
    pub(super) fn new(s: &StateDict, features: &Tensor, prompt: &Tensor) -> Result<Self> {
        let n = features.dim(0)?;
        let pos = Tensor::arange(0u32, n as u32, features.device())?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?;
        let phase = pos.broadcast_mul(s.get("cfm.estimator.rotary_embed.inv_freq")?)?;
        Ok(Self {
            text: embed_text(s, features)?,
            prompt: prompt.pad_with_zeros(0, 0, n - prompt.dim(0)?)?,
            cos: phase.cos()?,
            sin: phase.sin()?,
        })
    }

    fn attention(&self, s: &StateDict, key: &str, x: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let heads = |name: &str| -> Result<Tensor> {
            let projected = linear(s, &format!("{key}.attn.to_{name}"), x)?;
            // Upstream applies a 64-channel rotation to the *unsplit* projection.
            let rotated = if name == "v" {
                projected
            } else {
                let first = projected
                    .narrow(1, 0, 64)?
                    .contiguous()?
                    .reshape((1, 1, n, 64))?;
                let first = rotary_emb::rope_i(&first, &self.cos, &self.sin)?.reshape((n, 64))?;
                Tensor::cat(&[first, projected.narrow(1, 64, 960)?], 1)?
            };
            Ok(rotated
                .reshape((n, 16, 64))?
                .transpose(0, 1)?
                .contiguous()?)
        };
        let q = heads("q")?;
        let k = heads("k")?;
        let v = heads("v")?;
        let scores = q.matmul(&k.t()?)?.affine(0.125, 0.)?;
        let y = ops::softmax_last_dim(&scores)?
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, 1024))?;
        linear(s, &format!("{key}.attn.to_out.0"), &y)
    }

    pub(super) fn predict(
        &self,
        s: &StateDict,
        x: &Tensor,
        time: f32,
        dt: Option<f32>,
        negative: bool,
    ) -> Result<Tensor> {
        let d = x.device();
        let embed = |name: &str, t: f32| -> Result<Tensor> {
            let freq: Vec<_> = (0..128)
                .map(|i| (-(i as f32) * (10000f32.ln() / 127.)).exp() * (1000. * t))
                .collect();
            let phase = Tensor::new(freq.as_slice(), d)?.unsqueeze(0)?;
            let input = Tensor::cat(&[phase.sin()?, phase.cos()?], 1)?;
            let h = linear(s, &format!("{name}.time_mlp.0"), &input)?.silu()?;
            linear(s, &format!("{name}.time_mlp.2"), &h)
        };
        let mut t = embed("time_embed", time)?;
        if let Some(dt) = dt {
            t = t.add(&embed("d_embed", dt)?)?;
        }
        let t = t.silu()?;
        let prompt = if negative {
            self.prompt.zeros_like()?
        } else {
            self.prompt.clone()
        };
        let input = Tensor::cat(&[x, &prompt, &self.text], 1)?;
        let mut h = linear(s, "input_embed.proj", &input)?;
        let mut y = h.clone();
        for i in [0, 2] {
            let key = format!("cfm.estimator.input_embed.conv_pos_embed.conv1d.{i}");
            y = ops::mish(&sequence_conv(s, &key, &y, 16)?)?;
        }
        h = h.add(&y)?;
        let one = Tensor::ones(1024, DType::F32, d)?;
        let zero = one.zeros_like()?;
        let modulate = |h: &Tensor, shift: &Tensor, scale: &Tensor| -> Result<Tensor> {
            let z = ops::layer_norm(h, &one, &zero, 1e-6)?;
            Ok(z.broadcast_mul(&(scale + 1.)?)?.broadcast_add(shift)?)
        };
        for i in 0..22 {
            let key = format!("transformer_blocks.{i}");
            let p = linear(s, &format!("{key}.attn_norm.linear"), &t)?.chunk(6, 1)?;
            let z = modulate(&h, &p[0], &p[1])?;
            h = h.add(&self.attention(s, &key, &z)?.broadcast_mul(&p[2])?)?;
            let z = modulate(&h, &p[3], &p[4])?;
            let z = linear(s, &format!("{key}.ff.ff.0.0"), &z)?.gelu()?;
            h = h.add(&linear(s, &format!("{key}.ff.ff.2"), &z)?.broadcast_mul(&p[5])?)?;
        }
        let p = linear(s, "norm_out.linear", &t)?.chunk(2, 1)?;
        linear(s, "proj_out", &modulate(&h, &p[1], &p[0])?)
    }
}

/// The projection weights are referenced by name at inference. Check every
/// block before a new model can displace a working one in a live pipeline.
pub(super) fn validate(s: &StateDict, version: crate::config::FlowVariant) -> Result<()> {
    let check = |key: &str, shape: &[usize]| -> Result<()> {
        let tensor = s.get(key)?;
        if tensor.dims() != shape {
            return Err(crate::Error::ModelLoadError(format!(
                "expected {key} {shape:?}, got {:?}",
                tensor.dims()
            )));
        }
        Ok(())
    };
    let layer = |prefix: &str, shape: &[usize]| -> Result<()> {
        check(&format!("{prefix}.weight"), shape)?;
        check(&format!("{prefix}.bias"), &shape[..1])
    };
    layer("bridge.0", &[512, 192, 1])?;
    for key in ["wns1.pre", "wns1.proj"] {
        layer(key, &[512, 512, 1])?;
    }
    check("cfm.estimator.rotary_embed.inv_freq", &[32])?;
    for key in ["time_embed", "d_embed"] {
        if version.is_v5() && key == "d_embed" {
            continue;
        }
        layer(&format!("cfm.estimator.{key}.time_mlp.0"), &[1024, 256])?;
        layer(&format!("cfm.estimator.{key}.time_mlp.2"), &[1024, 1024])?;
    }
    for i in 0..4 {
        let k = format!("cfm.estimator.text_embed.text_blocks.{i}");
        layer(&format!("{k}.dwconv"), &[512, 1, 7])?;
        layer(&format!("{k}.norm"), &[512])?;
        layer(&format!("{k}.pwconv1"), &[1024, 512])?;
        layer(&format!("{k}.pwconv2"), &[512, 1024])?;
        for p in ["gamma", "beta"] {
            check(&format!("{k}.grn.{p}"), &[1, 1, 1024])?;
        }
    }
    layer("cfm.estimator.input_embed.proj", &[1024, 712])?;
    for i in [0, 2] {
        layer(
            &format!("cfm.estimator.input_embed.conv_pos_embed.conv1d.{i}"),
            &[1024, 64, 31],
        )?;
    }
    for i in 0..22 {
        let k = format!("cfm.estimator.transformer_blocks.{i}");
        layer(&format!("{k}.attn_norm.linear"), &[6144, 1024])?;
        for name in ["q", "k", "v", "out.0"] {
            layer(&format!("{k}.attn.to_{name}"), &[1024, 1024])?;
        }
        layer(&format!("{k}.ff.ff.0.0"), &[2048, 1024])?;
        layer(&format!("{k}.ff.ff.2"), &[1024, 2048])?;
    }
    layer("cfm.estimator.norm_out.linear", &[2048, 1024])?;
    layer("cfm.estimator.proj_out", &[100, 1024])
}
