//! DiT hidden states are [time, channels] without padding. On CUDA, v5 Dev
//! stacks the two independent guidance branches along the row dimension.
use crate::{
    CancelToken, Result, check_cancelled,
    config::FlowVariant,
    utils::{Linear, StateDict},
};
use candle_core::{DType, Tensor};
use candle_nn::{ops, rotary_emb};

const BLOCKS: usize = 22;
const PROJECTIONS: [(&str, [usize; 2]); 6] = [
    ("attn.to_q", [1024, 1024]),
    ("attn.to_k", [1024, 1024]),
    ("attn.to_v", [1024, 1024]),
    ("attn.to_out.0", [1024, 1024]),
    ("ff.ff.0.0", [2048, 1024]),
    ("ff.ff.2", [1024, 2048]),
];

pub(super) fn conv(s: &StateDict, name: &str, x: &Tensor, groups: usize) -> Result<Tensor> {
    let w = s.get(&format!("{name}.weight"))?;
    let b = s.get(&format!("{name}.bias"))?;
    let out = x.contiguous()?.conv1d(w, w.dim(2)? / 2, 1, 1, groups)?;
    Ok(out.broadcast_add(&b.reshape((1, (), 1))?)?)
}

fn sequence_conv(s: &StateDict, key: &str, x: &Tensor, groups: usize) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && groups == 16 {
        return Ok(crate::models::flow_cuda::position(
            x,
            s.get(&format!("{key}.weight"))?,
            s.get(&format!("{key}.bias"))?,
        )?);
    }
    let y = conv(s, key, &x.t()?.unsqueeze(0)?, groups)?;
    Ok(y.squeeze(0)?.t()?.contiguous()?)
}

fn linear(s: &StateDict, name: &str, x: &Tensor) -> Result<Tensor> {
    s.get_linear(&format!("cfm.estimator.{name}"))?.forward(x)
}

// A single batched matmul over [channel, time, kernel] avoids 512 conv1d launches.
fn depthwise(s: &StateDict, key: &str, x: &Tensor) -> Result<Tensor> {
    let w = s.get(&format!("{key}.weight"))?;
    let b = s.get(&format!("{key}.bias"))?;
    let width = w.dim(2)?;
    let windows = x
        .pad_with_zeros(0, width / 2, width / 2)?
        .t()?
        .unfold(1, width, 1)?
        .contiguous()?;
    let y = windows.matmul(&w.t()?)?.squeeze(2)?.t()?;
    Ok(y.broadcast_add(b)?)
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
        let y = depthwise(s, &format!("{prefix}.dwconv"), &x)?;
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

struct Modulation {
    scale: Tensor,
    shift: Tensor,
}

impl Modulation {
    fn new(shift: &Tensor, scale: &Tensor) -> Result<Self> {
        Ok(Self {
            scale: (scale + 1.)?,
            shift: shift.clone(),
        })
    }

    fn apply(&self, h: &Tensor) -> Result<Tensor> {
        Ok(ops::layer_norm(h, &self.scale, &self.shift, 1e-6)?)
    }
}

struct BlockModulation {
    attention: Modulation,
    attention_gate: Tensor,
    ff: Modulation,
    ff_gate: Tensor,
}

// Time conditioning depends only on the model and its fixed integration grid.
// Both CFG branches, all chunks and all voices use the same parameters.
pub(super) struct TimeStep {
    blocks: Vec<BlockModulation>,
    output: Modulation,
}

pub(super) struct Schedules {
    standard: Vec<TimeStep>,
    fast: Option<Vec<TimeStep>>,
}

impl Schedules {
    pub(super) fn new(weights: &mut StateDict, version: FlowVariant) -> Result<Self> {
        use FlowVariant::*;
        let (steps, fast_steps) = match version {
            V3 | V5Dev => (32, Some(8)),
            V4 => (32, Some(16)),
            V5Turbo => (4, None),
        };
        // Tensor clones share storage. Build each grid before discarding the projections.
        // V3/V4 embed dt itself, so subsampling the standard grid would be incorrect.
        let fast = fast_steps
            .map(|n| TimeStep::schedule(&mut weights.clone(), version, n))
            .transpose()?;
        let standard = TimeStep::schedule(weights, version, steps)?;
        Ok(Self { standard, fast })
    }

    pub(super) fn select(&self, fast: bool) -> &[TimeStep] {
        match &self.fast {
            Some(steps) if fast => steps,
            _ => &self.standard,
        }
    }
}

impl TimeStep {
    fn schedule(weights: &mut StateDict, version: FlowVariant, steps: usize) -> Result<Vec<Self>> {
        // Consume the projection weights so the loaded model retains only their outputs.
        let mut take = |name: &str| -> Result<Linear> {
            let key = format!("cfm.estimator.{name}");
            Ok(Linear::new(
                weights.remove(&format!("{key}.weight"))?,
                Some(weights.remove(&format!("{key}.bias"))?),
            ))
        };
        let dt = 1. / steps as f32;
        let mut embed = |name: &str, times: &[f32]| -> Result<Tensor> {
            let input = take(&format!("{name}.time_mlp.0"))?;
            let output = take(&format!("{name}.time_mlp.2"))?;
            let mut freq = Vec::with_capacity(times.len() * 128);
            for &t in times {
                freq.extend(
                    (0..128).map(|i| (-(i as f32) * (10000f32.ln() / 127.)).exp() * (1000. * t)),
                );
            }
            let phase = Tensor::from_vec(freq, (times.len(), 128), input.weight.device())?;
            let x = Tensor::cat(&[phase.sin()?, phase.cos()?], 1)?;
            output.forward(&input.forward(&x)?.silu()?)
        };
        let times: Vec<_> = (0..steps).map(|i| i as f32 * dt).collect();
        let mut t = embed("time_embed", &times)?;
        if !version.is_v5() {
            t = t.broadcast_add(&embed("d_embed", &[dt])?)?;
        }
        let t = t.silu()?;
        // The final norm uses scale, shift (reversed from the blocks).
        let output = take("norm_out.linear")?.forward(&t)?;
        let mut schedule = Vec::with_capacity(steps);
        for j in 0..steps {
            let p = output.get(j)?.chunk(2, 0)?;
            schedule.push(Self {
                blocks: Vec::with_capacity(BLOCKS),
                output: Modulation::new(&p[1], &p[0])?,
            });
        }
        for i in 0..BLOCKS {
            let layer = take(&format!("transformer_blocks.{i}.attn_norm.linear"))?;
            let params = layer.forward(&t)?;
            for (j, step) in schedule.iter_mut().enumerate() {
                let p = params.get(j)?.chunk(6, 0)?;
                step.blocks.push(BlockModulation {
                    attention: Modulation::new(&p[0], &p[1])?,
                    attention_gate: p[2].clone(),
                    ff: Modulation::new(&p[3], &p[4])?,
                    ff_gate: p[5].clone(),
                });
            }
        }
        Ok(schedule)
    }
}

/// Keep the logical [out, in] shape, but give CUDA matmul a contiguous
/// [in, out] operand. Replace one tensor at a time before cloning the map.
pub(super) fn prepare_projections(weights: &mut StateDict) -> Result<()> {
    for i in 0..BLOCKS {
        for (name, _) in PROJECTIONS {
            let key = format!("cfm.estimator.transformer_blocks.{i}.{name}.weight");
            let w = weights.get_mut(&key)?;
            *w = w.t()?.contiguous()?.t()?;
        }
    }
    Ok(())
}

// Keep the bias separate until the next operation so CUDA can apply it
// without a second pass over a full [time, channels] matrix.
struct Projection {
    values: Tensor,
    bias: Tensor,
}

fn project(s: &StateDict, name: &str, x: &Tensor) -> Result<Projection> {
    let key = format!("cfm.estimator.{name}");
    let weight = s.get(&format!("{key}.weight"))?;
    Ok(Projection {
        values: x.matmul(&weight.t()?)?,
        bias: s.get(&format!("{key}.bias"))?.clone(),
    })
}

impl Projection {
    fn biased(&self) -> candle_core::Result<Tensor> {
        self.values.broadcast_add(&self.bias)
    }

    fn gelu(&self) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.values.device().is_cuda() {
            return crate::models::flow_cuda::gelu(&self.values, &self.bias);
        }
        self.biased()?.gelu()
    }

    fn residual(&self, gate: &Tensor, h: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.values.device().is_cuda() {
            return crate::models::flow_cuda::residual(&self.values, &self.bias, gate, h);
        }
        h.add(&self.biased()?.broadcast_mul(gate)?)
    }
}

fn attention(
    q: &Projection,
    k: &Projection,
    v: &Projection,
    cos: &Tensor,
    sin: &Tensor,
    skip: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if q.values.device().is_cuda() {
        let inputs = [q, k, v].map(|p| (&p.values, &p.bias));
        return Ok(crate::models::flow_cuda::attention(inputs, cos, sin, skip)?);
    }
    let n = q.values.dim(0)?;
    let heads = |x: &Tensor| x.reshape((n, 16, 64))?.transpose(0, 1)?.contiguous();
    // Upstream applies RoPE to the first 64 channels of the unsplit projection.
    let rotate = |x: &Tensor| -> Result<Tensor> {
        let first = x.narrow(1, 0, 64)?.contiguous()?.reshape((1, 1, n, 64))?;
        let first = rotary_emb::rope_i(&first, cos, sin)?.reshape((n, 64))?;
        Ok(heads(&Tensor::cat(&[first, x.narrow(1, 64, 960)?], 1)?)?)
    };
    let q = rotate(&q.biased()?)?.narrow(1, skip, n - skip)?;
    let k = rotate(&k.biased()?)?;
    // Scale before producing the much larger score matrix.
    let scores = q.affine(0.125, 0.)?.matmul(&k.t()?)?;
    Ok(ops::softmax_last_dim(&scores)?
        .matmul(&heads(&v.biased()?)?)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((n - skip, 1024))?)
}

// Two width-31 position convolutions can mix 30 frames across the seam.
pub(super) const RADIUS: usize = 30;

pub(super) type ReferenceKv = Vec<(Tensor, Tensor)>;

enum Prefix<'a> {
    Full,
    Record(&'a mut ReferenceKv),
    Reuse(&'a ReferenceKv, usize),
}

pub(super) struct Condition {
    text: Tensor,
    prompt: Tensor,
    prompt_len: usize,
    input_prefix: [Option<Tensor>; 2],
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
            prompt_len: prompt.dim(0)?,
            input_prefix: [None, None],
            cos: phase.cos()?,
            sin: phase.sin()?,
        })
    }

    fn embed_input(s: &StateDict, input: &Tensor) -> Result<Tensor> {
        let h = linear(s, "input_embed.proj", input)?;
        let mut y = h.clone();
        for i in [0, 2] {
            let key = format!("cfm.estimator.input_embed.conv_pos_embed.conv1d.{i}");
            y = ops::mish(&sequence_conv(s, &key, &y, 16)?)?;
        }
        Ok(h.add(&y)?)
    }

    // Turbo fast mode approximates the bidirectional reference states with a
    // reference-only pass. No generated speech or target text enters this cache.
    pub(super) fn reference_kv(
        s: &StateDict,
        features: &Tensor,
        prompt: &Tensor,
        steps: &[TimeStep],
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<ReferenceKv>> {
        let condition = Self::new(s, features, prompt)?;
        let input = Tensor::cat(&[&prompt.zeros_like()?, prompt, &condition.text], 1)?;
        let h = Self::embed_input(s, &input)?;
        steps
            .iter()
            .map(|step| {
                // Time modulation changes every layer, even for identical input.
                let mut kv = Vec::with_capacity(BLOCKS);
                condition.blocks(s, h.clone(), step, Prefix::Record(&mut kv), cancel)?;
                Ok(kv)
            })
            .collect()
    }

    fn input(&mut self, s: &StateDict, target: &Tensor, negative: bool) -> Result<Tensor> {
        // Cache only rows independent of the target, separately for each CFG branch.
        // Recompute with 30 rows of left context to preserve the seam.
        let fixed = self.prompt_len.saturating_sub(RADIUS);
        let cache = &mut self.input_prefix[negative as usize];
        let start = if cache.is_some() {
            fixed.saturating_sub(RADIUS)
        } else {
            0
        };
        let n = self.text.dim(0)?;
        let x = target.pad_with_zeros(0, self.prompt_len - start, 0)?;
        let mut prompt = self.prompt.narrow(0, start, n - start)?;
        if negative {
            prompt = prompt.zeros_like()?;
        }
        let input = Tensor::cat(&[x, prompt, self.text.narrow(0, start, n - start)?], 1)?;
        let h = Self::embed_input(s, &input)?;
        if let Some(prefix) = cache {
            return Ok(Tensor::cat(
                &[&*prefix, &h.narrow(0, fixed - start, n - fixed)?],
                0,
            )?);
        }
        if fixed > RADIUS {
            *cache = Some(h.narrow(0, 0, fixed)?);
        }
        Ok(h)
    }

    pub(super) fn predict(
        &mut self,
        s: &StateDict,
        x: &Tensor,
        step: &TimeStep,
        guided: bool,
        reference: Option<(&ReferenceKv, usize)>,
        cancel: Option<&CancelToken>,
    ) -> Result<Tensor> {
        let positive = self.input(s, x, false)?;
        let output = |h: Tensor| linear(s, "proj_out", &step.output.apply(&h)?);
        if !guided {
            let prefix = match reference {
                Some((kv, frames)) if frames > 0 => Prefix::Reuse(kv, frames),
                _ => Prefix::Full,
            };
            return output(self.blocks(s, positive, step, prefix, cancel)?);
        }
        check_cancelled(cancel)?;
        let negative = self.input(s, x, true)?;
        let transform = |h| output(self.blocks(s, h, step, Prefix::Full, cancel)?);
        let (v, negative) = if x.device().is_cuda() {
            // Share the projection launches, but keep two independent attention maps.
            let both = transform(Tensor::cat(&[positive, negative], 0)?)?;
            let len = x.dim(0)?;
            (both.narrow(0, 0, len)?, both.narrow(0, len, len)?)
        } else {
            (transform(positive)?, transform(negative)?)
        };
        Ok(v.add(&v.sub(&negative)?.affine(1.30, 0.)?)?)
    }

    fn blocks(
        &self,
        s: &StateDict,
        mut h: Tensor,
        step: &TimeStep,
        mut prefix: Prefix<'_>,
        cancel: Option<&CancelToken>,
    ) -> Result<Tensor> {
        let n = self.text.dim(0)?;
        let fixed = match prefix {
            Prefix::Reuse(_, len) => len,
            _ => 0,
        };
        if fixed > 0 {
            h = h.narrow(0, fixed, n - fixed)?;
        }
        for (i, block) in step.blocks.iter().enumerate() {
            check_cancelled(cancel)?;
            let key = format!("transformer_blocks.{i}");
            // Only target rows reach the solver. The last layer still needs all keys and values.
            let skip = if i + 1 == BLOCKS {
                self.prompt_len
            } else {
                fixed
            };
            let z = block.attention.apply(&h)?;
            let qkv = |name: &str| project(s, &format!("{key}.attn.to_{name}"), &z);
            let mut k = qkv("k")?;
            let mut v = qkv("v")?;
            if let Prefix::Record(cache) = &mut prefix {
                cache.push((k.values.clone(), v.values.clone()));
                if i + 1 == BLOCKS {
                    break;
                }
            }
            let mut q = qkv("q")?;
            if let Prefix::Reuse(cache, _) = &prefix {
                // Keep absolute RoPE positions. Attention skips the padded query
                // rows and applies the projection bias once to the combined K/V.
                let (key, value) = &cache[i];
                q.values = q.values.pad_with_zeros(0, fixed, 0)?;
                k.values = Tensor::cat(&[key.narrow(0, 0, fixed)?, k.values], 0)?;
                v.values = Tensor::cat(&[value.narrow(0, 0, fixed)?, v.values], 0)?;
            }
            let a = attention(&q, &k, &v, &self.cos, &self.sin, skip)?;
            if skip > fixed {
                h = h
                    .reshape(((), n - fixed, 1024))?
                    .narrow(1, skip - fixed, n - skip)?
                    .contiguous()?
                    .reshape(((), 1024))?;
            }
            h = project(s, &format!("{key}.attn.to_out.0"), &a)?
                .residual(&block.attention_gate, &h)?;
            let z = block.ff.apply(&h)?;
            let z = project(s, &format!("{key}.ff.ff.0.0"), &z)?.gelu()?;
            h = project(s, &format!("{key}.ff.ff.2"), &z)?.residual(&block.ff_gate, &h)?;
        }
        Ok(h)
    }
}

/// The projection weights are referenced by name at inference. Check every
/// block before a new model can displace a working one in a live pipeline.
pub(super) fn validate(s: &StateDict, version: FlowVariant) -> Result<()> {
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
    for i in 0..BLOCKS {
        let k = format!("cfm.estimator.transformer_blocks.{i}");
        layer(&format!("{k}.attn_norm.linear"), &[6144, 1024])?;
        for (name, shape) in PROJECTIONS {
            layer(&format!("{k}.{name}"), &shape)?;
        }
    }
    layer("cfm.estimator.norm_out.linear", &[2048, 1024])?;
    layer("cfm.estimator.proj_out", &[100, 1024])
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    #[test]
    fn packed_projections_preserve_values_and_make_the_matmul_operand_contiguous() -> Result<()> {
        let w = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
        let mut tensors = HashMap::new();
        for i in 0..BLOCKS {
            for (name, _) in PROJECTIONS {
                let key = format!("cfm.estimator.transformer_blocks.{i}.{name}.weight");
                tensors.insert(key, w.clone());
            }
        }
        let mut weights = StateDict::new(tensors);
        prepare_projections(&mut weights)?;
        for packed in weights.as_hash_map().values() {
            assert_eq!(packed.to_vec2::<f32>()?, w.to_vec2::<f32>()?);
            assert!(packed.t()?.is_contiguous());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_position_convolution_matches_grouped_candle() -> Result<()> {
        let d = &Device::new_cuda_with_stream(0)?;
        let w = Tensor::randn(0f32, 0.02, (1024, 64, 31), d)?;
        let b = Tensor::randn(0f32, 0.1, 1024, d)?;
        let weights = StateDict::new(HashMap::from([
            ("pos.weight".into(), w),
            ("pos.bias".into(), b),
        ]));
        for n in [1, 29, 128, 213, 1000] {
            let x = Tensor::randn(0f32, 0.5, (n, 1024), d)?;
            let y = sequence_conv(&weights, "pos", &x, 16)?;
            let expected = conv(&weights, "pos", &x.t()?.unsqueeze(0)?, 16)?;
            let diff = (y - expected.squeeze(0)?.t()?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-5, "position convolution on {n} rows: {diff}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_projection_matches_separate_bias_gelu_and_residual() -> Result<()> {
        let d = &Device::new_cuda(0)?;
        for n in [1, 33, 1000, 2000] {
            let projection = |width| -> Result<Projection> {
                Ok(Projection {
                    values: Tensor::randn(0f32, 2., (n, width), d)?,
                    bias: Tensor::randn(0f32, 0.5, (2, width), d)?.get(1)?,
                })
            };
            let ff = projection(2048)?;
            let diff = (ff.gelu()? - ff.biased()?.gelu()?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-6, "GELU on {n} rows: {diff}");
            let out = projection(1024)?;
            let gate = Tensor::randn(0f32, 1., 1024, d)?;
            let h = Tensor::randn(0f32, 1., (n + 1, 1024), d)?.narrow(0, 1, n)?;
            let expected = h.add(&out.biased()?.broadcast_mul(&gate)?)?;
            let diff = (out.residual(&gate, &h)? - expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(diff, 0., "residual on {n} rows");
            assert!(out.gelu().is_err());
            assert!(out.residual(&ff.bias, &h).is_err());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_attention_matches_candle_across_tiles_and_prompt_offsets() -> Result<()> {
        let gpu = &Device::new_cuda(0)?;
        let cpu = &Device::Cpu;
        for n in [1, 31, 32, 33, 63, 64, 65, 652, 1000] {
            let qkv = Tensor::randn(0f32, 1., (3, n + 1, 1024), cpu)?;
            let phase = Tensor::randn(0f32, 2., (n, 32), cpu)?;
            let cos = phase.cos()?;
            let sin = phase.sin()?;
            let bias = Tensor::randn(0f32, 0.2, (3, 1024), cpu)?;
            let rows = |t: &Tensor, b: &Tensor, i| -> Result<Projection> {
                Ok(Projection {
                    values: t.get(i)?.narrow(0, 1, n)?,
                    bias: b.get(i)?,
                })
            };
            let expected = attention(
                &rows(&qkv, &bias, 0)?,
                &rows(&qkv, &bias, 1)?,
                &rows(&qkv, &bias, 2)?,
                &cos,
                &sin,
                0,
            )?;
            let qkv = qkv.to_device(gpu)?;
            let bias = bias.to_device(gpu)?;
            let q = rows(&qkv, &bias, 0)?;
            let k = rows(&qkv, &bias, 1)?;
            let v = rows(&qkv, &bias, 2)?;
            let (cos, sin) = (cos.to_device(gpu)?, sin.to_device(gpu)?);
            for skip in [0, n / 2, n - 1] {
                let actual = attention(&q, &k, &v, &cos, &sin, skip)?.to_device(cpu)?;
                let diff = (expected.narrow(0, skip, n - skip)? - actual)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(diff < 2e-5, "{n} rows, {skip} skipped: {diff}");
            }
            // Two branches, same keys, opposite values. Mixing the maps would
            // cancel both signals and leave only the shared projection bias.
            let stack = |p: &Projection, second: &Tensor| -> Result<Projection> {
                Ok(Projection {
                    values: Tensor::cat(&[&p.values, second], 0)?,
                    bias: p.bias.clone(),
                })
            };
            let skip = n / 2;
            let actual = attention(
                &stack(&q, &q.values)?,
                &stack(&k, &k.values)?,
                &stack(&v, &v.values.neg()?)?,
                &cos,
                &sin,
                skip,
            )?
            .to_device(cpu)?;
            let pos = expected.narrow(0, skip, n - skip)?;
            let neg = pos.neg()?.broadcast_add(&(v.bias.to_device(cpu)? * 2.)?)?;
            let diff = (actual - Tensor::cat(&[pos, neg], 0)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 2e-5, "guidance with {n} rows: {diff}");
            assert!(attention(&q, &k, &v, &cos, &sin, n).is_err());
            assert!(attention(&q, &k, &v, &cos, &q.values, 0).is_err());
            let strided = Tensor::zeros((n, 1025), DType::F32, gpu)?.narrow(1, 1, 1024)?;
            let strided = Projection {
                values: strided,
                bias: q.bias,
            };
            assert!(attention(&strided, &k, &v, &cos, &sin, 0).is_err());
        }
        Ok(())
    }

    #[test]
    fn batched_depthwise_matches_grouped_convolution() -> Result<()> {
        let d = &Device::Cpu;
        let w = Tensor::arange(-10f32, 11., d)?.reshape((3, 1, 7))?;
        let weights = StateDict::new(HashMap::from([
            ("dw.weight".into(), w),
            ("dw.bias".into(), Tensor::new(&[-2f32, 3., 5.], d)?),
        ]));
        for n in [1, 4, 11] {
            let x = Tensor::arange(0f32, (n * 3) as f32, d)?.reshape((n, 3))?;
            let expected = sequence_conv(&weights, "dw", &x, 3)?;
            let actual = depthwise(&weights, "dw", &x)?;
            assert_eq!(actual.to_vec2::<f32>()?, expected.to_vec2::<f32>()?);
        }
        Ok(())
    }

    #[test]
    fn cached_input_matches_fresh_convolutions_for_both_guidance_branches() -> Result<()> {
        let d = &Device::Cpu;
        let mut weights = HashMap::new();
        let mut layer = |name: &str, weight: Tensor| -> Result<()> {
            let key = format!("cfm.estimator.input_embed.{name}");
            weights.insert(format!("{key}.bias"), Tensor::zeros(16, DType::F32, d)?);
            weights.insert(format!("{key}.weight"), weight);
            Ok(())
        };
        layer("proj", Tensor::ones((16, 7), DType::F32, d)?)?;
        for i in [0, 2] {
            layer(
                &format!("conv_pos_embed.conv1d.{i}"),
                (Tensor::ones((16, 1, 31), DType::F32, d)? / 31.)?,
            )?;
        }
        let weights = StateDict::new(weights);
        for prompt_len in [29, 60, 61, 96] {
            let fresh = || -> Result<Condition> {
                Ok(Condition {
                    text: Tensor::ones((prompt_len + 7, 3), DType::F32, d)?,
                    prompt: Tensor::ones((prompt_len, 2), DType::F32, d)?
                        .pad_with_zeros(0, 0, 7)?,
                    prompt_len,
                    input_prefix: [None, None],
                    cos: Tensor::new(0f32, d)?,
                    sin: Tensor::new(0f32, d)?,
                })
            };
            let mut cached = fresh()?;
            for value in [0., 1., -2.] {
                let x = (Tensor::ones((7, 2), DType::F32, d)? * value)?;
                for negative in [false, true] {
                    let expected = fresh()?.input(&weights, &x, negative)?;
                    let actual = cached.input(&weights, &x, negative)?;
                    let diff = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(
                        diff < 1e-5,
                        "prompt {prompt_len}, negative {negative}: {diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn schedule_matches_per_step_conditioning() -> Result<()> {
        use FlowVariant::*;
        let d = &Device::Cpu;
        let h = Tensor::new(&[[-2f32, 2.]], d)?;
        let one = Tensor::ones(2, DType::F32, d)?;
        let norm = ops::layer_norm(&h, &one, &one.zeros_like()?, 1e-6)?;
        for (version, fast_steps) in [(V3, 8), (V4, 16), (V5Dev, 8), (V5Turbo, 4)] {
            // Select the first sine frequency, then project to distinct shifts, scales and gates.
            let mut weights = HashMap::new();
            let mut layer = |name: &str, weight: Tensor, bias: Tensor| {
                let key = format!("cfm.estimator.{name}");
                weights.insert(format!("{key}.weight"), weight);
                weights.insert(format!("{key}.bias"), bias);
            };
            let mut sine = [0f32; 256];
            sine[0] = 1.;
            for name in ["time_embed", "d_embed"] {
                if version.is_v5() && name == "d_embed" {
                    continue;
                }
                let zero = Tensor::zeros(1, DType::F32, d)?;
                layer(
                    &format!("{name}.time_mlp.0"),
                    Tensor::new(&[sine], d)?,
                    zero.clone(),
                );
                layer(
                    &format!("{name}.time_mlp.2"),
                    Tensor::new(&[[1f32]], d)?,
                    zero,
                );
            }
            for i in 0..BLOCKS {
                layer(
                    &format!("transformer_blocks.{i}.attn_norm.linear"),
                    Tensor::ones((12, 1), DType::F32, d)?,
                    Tensor::arange(0f32, 12., d)?,
                );
            }
            layer(
                "norm_out.linear",
                Tensor::ones((4, 1), DType::F32, d)?,
                Tensor::arange(0f32, 4., d)?,
            );
            let mut weights = StateDict::new(weights);
            let schedules = Schedules::new(&mut weights, version)?;
            assert!(weights.is_empty());
            let normal_steps = if version == V5Turbo { 4 } else { 32 };
            for (fast, steps) in [(false, normal_steps), (true, fast_steps)] {
                let schedule = schedules.select(fast);
                assert_eq!(schedule.len(), steps);
                let dt = 1. / steps as f32;
                let silu = |x: f32| x / (1. + (-x).exp());
                let embed = |t: f32| silu((1000. * t).sin());
                let delta = if matches!(version, V3 | V4) {
                    embed(dt)
                } else {
                    0.
                };
                for (i, step) in schedule.iter().enumerate() {
                    let t = silu(embed(i as f32 * dt) + delta);
                    let p = |offset: f32| Tensor::new(&[t + offset, t + offset + 1.], d);
                    let check = |actual: &Tensor, expected: &Tensor| -> Result<()> {
                        let error = actual.sub(expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                        assert!(error < 1e-5, "{version:?} step {i}: {error}");
                        Ok(())
                    };
                    let modulate = |shift, scale| {
                        norm.broadcast_mul(&(p(scale)? + 1.)?)?
                            .broadcast_add(&p(shift)?)
                    };
                    assert_eq!(step.blocks.len(), BLOCKS);
                    let block = &step.blocks[BLOCKS - 1];
                    check(&block.attention.apply(&h)?, &modulate(0., 2.)?)?;
                    check(&block.attention_gate, &p(4.)?)?;
                    check(&block.ff.apply(&h)?, &modulate(6., 8.)?)?;
                    check(&block.ff_gate, &p(10.)?)?;
                    check(&step.output.apply(&h)?, &modulate(2., 0.)?)?;
                }
            }
        }
        Ok(())
    }
}
