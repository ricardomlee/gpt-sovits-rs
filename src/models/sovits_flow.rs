//! Flow modules for SoVITS
//!
//! Implementation matching the actual model structure

use crate::utils::{Conv1dWeightNorm, StateDict};
use crate::{Error, Result};
use candle_core::{DType, Device, Tensor};

/// WaveNet Encoder for Flow-based models
#[derive(Debug, Clone)]
pub struct WN {
    in_layers: Vec<Conv1dWeightNorm>,
    res_skip_layers: Vec<Conv1dWeightNorm>,
    cond_layer: Option<Conv1dWeightNorm>,
    n_layers: usize,
}

impl WN {
    /// Load WN from state dict
    pub fn load(
        state_dict: &StateDict,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut in_layers = Vec::new();
        let mut res_skip_layers = Vec::new();

        // Load in_layers
        let mut i = 0;
        loop {
            let key = format!("{}.in_layers.{}.weight_v", prefix, i);
            if !state_dict.contains(&key) {
                break;
            }
            in_layers.push(Self::load_conv(
                state_dict,
                &format!("{}.in_layers.{}", prefix, i),
                device,
                dtype,
            )?);
            i += 1;
        }

        // Load res_skip_layers
        i = 0;
        loop {
            let key = format!("{}.res_skip_layers.{}.weight_v", prefix, i);
            if !state_dict.contains(&key) {
                break;
            }
            res_skip_layers.push(Self::load_conv(
                state_dict,
                &format!("{}.res_skip_layers.{}", prefix, i),
                device,
                dtype,
            )?);
            i += 1;
        }

        if in_layers.is_empty() || in_layers.len() != res_skip_layers.len() {
            return Err(Error::ModelLoadError(format!(
                "{prefix}: expected nonempty, matching input and residual/skip layers, found {} and {}",
                in_layers.len(),
                res_skip_layers.len()
            )));
        }
        for (group, loaded) in [
            ("in_layers", in_layers.len()),
            ("res_skip_layers", res_skip_layers.len()),
        ] {
            let group_prefix = format!("{prefix}.{group}.");
            let stored = state_dict
                .keys()
                .filter(|key| key.starts_with(&group_prefix) && key.ends_with(".weight_v"))
                .count();
            if stored != loaded {
                return Err(Error::ModelLoadError(format!(
                    "{prefix}: {group} indices must be contiguous from zero; found {stored} weights but loaded {loaded} layers"
                )));
            }
        }

        // Load condition layer (optional)
        let cond_layer = if state_dict.contains(&format!("{}.cond_layer.weight_v", prefix)) {
            Some(Self::load_conv(
                state_dict,
                &format!("{}.cond_layer", prefix),
                device,
                dtype,
            )?)
        } else {
            None
        };

        let n_layers = in_layers.len();

        Ok(Self {
            in_layers,
            res_skip_layers,
            cond_layer,
            n_layers,
        })
    }

    fn load_conv(
        state_dict: &StateDict,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Conv1dWeightNorm> {
        let weight_g = state_dict
            .get(&format!("{}.weight_g", prefix))?
            .to_device(device)?
            .to_dtype(dtype)?;
        let weight_v = state_dict
            .get(&format!("{}.weight_v", prefix))?
            .to_device(device)?
            .to_dtype(dtype)?;
        let bias = state_dict
            .get(&format!("{}.bias", prefix))
            .ok()
            .cloned()
            .map(|t| t.to_device(device).and_then(|t| t.to_dtype(dtype)))
            .transpose()?;

        let weight_v_shape = weight_v.dims();
        let kernel_size = if weight_v_shape.len() >= 3 {
            weight_v_shape[2]
        } else {
            3
        };
        let padding = (kernel_size - 1) / 2;

        Conv1dWeightNorm::new_with_cached(weight_g, weight_v, bias, 1, padding, 1)
    }

    /// Forward pass through WaveNet
    pub fn forward(&self, x: &Tensor, x_mask: &Tensor, g: Option<&Tensor>) -> Result<Tensor> {
        // Project global conditioning once: [batch, gin_channels, 1] → [batch, 2*hidden*n_layers, 1]
        let g_proj = if let Some(g) = g {
            if let Some(cond) = &self.cond_layer {
                Some(cond.forward(g)?)
            } else {
                None
            }
        } else {
            None
        };

        let hidden_channels = x.dims()[1];
        let mut x = x.clone();
        let mut output: Option<Tensor> = None;

        for i in 0..self.n_layers {
            let in_layer = &self.in_layers[i];
            let res_skip_layer = &self.res_skip_layers[i];

            let x_masked = x.broadcast_mul(x_mask)?;
            let x_in = in_layer.forward(&x_masked)?;

            // Slice per-layer conditioning and apply fused_add_tanh_sigmoid_multiply
            let acts = if let Some(ref g) = g_proj {
                let cond_offset = i * 2 * hidden_channels;
                let g_l = g.narrow(1, cond_offset, 2 * hidden_channels)?;
                fused_add_tanh_sigmoid_multiply(&x_in, &g_l, hidden_channels, true)?
            } else {
                fused_tanh_sigmoid_multiply(&x_in, hidden_channels)?
            };

            let res_skip_acts = res_skip_layer.forward(&acts)?;

            if i < self.n_layers - 1 {
                // Residual and skip: split res_skip_acts
                let res_acts = res_skip_acts.narrow(1, 0, hidden_channels)?;
                let skip_acts = res_skip_acts.narrow(1, hidden_channels, hidden_channels)?;
                x = x.add(&res_acts)?.broadcast_mul(x_mask)?;
                output = Some(match output {
                    Some(acc) => acc.add(&skip_acts)?,
                    None => skip_acts,
                });
            } else {
                // Last layer: only skip output
                output = Some(match output {
                    Some(acc) => acc.add(&res_skip_acts)?,
                    None => res_skip_acts,
                });
            }
        }

        let output = match output {
            Some(acc) => acc,
            None => Tensor::zeros_like(&x)?,
        };
        Ok(output.broadcast_mul(x_mask)?)
    }
}

struct FusedUnconditionedGate {
    n_channels: usize,
}

impl candle_core::CustomOp1 for FusedUnconditionedGate {
    fn name(&self) -> &'static str {
        "fused-tanh-sigmoid-multiply"
    }

    fn cpu_fwd(
        &self,
        storage: &candle_core::CpuStorage,
        layout: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;

        let (batch, total_ch, time) = layout.shape().dims3()?;
        let n = self.n_channels;
        if total_ch < 2 * n {
            candle_core::bail!(
                "fused-tanh-sigmoid-multiply expected at least {} channels, got {}",
                2 * n,
                total_ch
            );
        }
        let out_shape = candle_core::Shape::from((batch, n, time));
        let sa = layout.stride();
        let oa = layout.start_offset();

        fn eval<T: Copy>(
            a: &[T],
            layout: &candle_core::Layout,
            n: usize,
            to_f32: impl Fn(T) -> f32,
            from_f32: impl Fn(f32) -> T,
        ) -> Vec<T> {
            let dims = layout.dims();
            let (batch, time) = (dims[0], dims[2]);
            let sa = layout.stride();
            let oa = layout.start_offset();
            let mut out = Vec::with_capacity(batch * n * time);
            if sa[2] == 1 {
                let ch_stride = sa[1];
                for bi in 0..batch {
                    let base = oa + bi * sa[0];
                    for ci in 0..n {
                        let t_row = &a[base + ci * ch_stride..base + ci * ch_stride + time];
                        let s_row =
                            &a[base + (ci + n) * ch_stride..base + (ci + n) * ch_stride + time];
                        for (&tv, &sv) in t_row.iter().zip(s_row) {
                            let tv = to_f32(tv).tanh();
                            let sv = 1.0f32 / (1.0f32 + (-to_f32(sv)).exp());
                            out.push(from_f32(tv * sv));
                        }
                    }
                }
            } else {
                for bi in 0..batch {
                    for ci in 0..n {
                        for ti in 0..time {
                            let tv = to_f32(a[oa + bi * sa[0] + ci * sa[1] + ti * sa[2]]).tanh();
                            let sv_in = to_f32(a[oa + bi * sa[0] + (ci + n) * sa[1] + ti * sa[2]]);
                            let sv = 1.0f32 / (1.0f32 + (-sv_in).exp());
                            out.push(from_f32(tv * sv));
                        }
                    }
                }
            }
            out
        }

        let out_storage = match storage {
            candle_core::CpuStorage::F32(a) => {
                candle_core::CpuStorage::F32(eval(a, layout, n, |v| v, |v| v))
            }
            candle_core::CpuStorage::F16(a) => candle_core::CpuStorage::F16(eval(
                a,
                layout,
                n,
                half::f16::to_f32,
                half::f16::from_f32,
            )),
            candle_core::CpuStorage::BF16(a) => candle_core::CpuStorage::BF16(eval(
                a,
                layout,
                n,
                half::bf16::to_f32,
                half::bf16::from_f32,
            )),
            candle_core::CpuStorage::F64(a) => {
                let mut out = Vec::with_capacity(batch * n * time);
                for bi in 0..batch {
                    for ci in 0..n {
                        for ti in 0..time {
                            let tv = a[oa + bi * sa[0] + ci * sa[1] + ti * sa[2]].tanh();
                            let sv_in = a[oa + bi * sa[0] + (ci + n) * sa[1] + ti * sa[2]];
                            let sv = 1.0f64 / (1.0f64 + (-sv_in).exp());
                            out.push(tv * sv);
                        }
                    }
                }
                candle_core::CpuStorage::F64(out)
            }
            _ => {
                return Err(candle_core::Error::UnsupportedDTypeForOp(
                    storage.dtype(),
                    self.name(),
                ));
            }
        };
        Ok((out_storage, out_shape))
    }
}

struct FusedAddTanhSigmoidMultiply {
    n_channels: usize,
}

impl candle_core::CustomOp2 for FusedAddTanhSigmoidMultiply {
    fn name(&self) -> &'static str {
        "fused-add-tanh-sigmoid-multiply"
    }

    fn cpu_fwd(
        &self,
        s1: &candle_core::CpuStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CpuStorage,
        l2: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;

        let (batch, total_ch, time) = l1.shape().dims3()?;
        let (b_batch, b_ch, b_time) = l2.shape().dims3()?;
        let n = self.n_channels;
        if total_ch < 2 * n || (b_ch != 1 && b_ch < 2 * n) {
            candle_core::bail!(
                "fused-add-tanh-sigmoid-multiply channel mismatch: a={:?}, b={:?}, n={}",
                l1.dims(),
                l2.dims(),
                n
            );
        }
        if (b_batch != 1 && b_batch != batch) || (b_time != 1 && b_time != time) {
            candle_core::bail!(
                "fused-add-tanh-sigmoid-multiply shape mismatch: a={:?}, b={:?}",
                l1.dims(),
                l2.dims()
            );
        }

        let out_shape = candle_core::Shape::from((batch, n, time));
        let sa = l1.stride();
        let oa = l1.start_offset();
        let sb = l2.stride();
        let ob = l2.start_offset();

        #[allow(clippy::too_many_arguments)]
        fn eval<T: Copy>(
            a: &[T],
            oa: usize,
            sa: &[usize],
            b: &[T],
            ob: usize,
            sb: &[usize],
            batch: usize,
            n: usize,
            time: usize,
            b_batch: usize,
            b_ch: usize,
            b_time: usize,
            to_f32: impl Fn(T) -> f32,
            from_f32: impl Fn(f32) -> T,
        ) -> Vec<T> {
            let mut out = Vec::with_capacity(batch * n * time);
            let fast_time_broadcast = sa[2] == 1 && b_time == 1 && b_ch >= 2 * n;
            if fast_time_broadcast {
                for bi in 0..batch {
                    let bb = if b_batch == 1 { 0 } else { bi };
                    let a_base = oa + bi * sa[0];
                    let b_base = ob + bb * sb[0];
                    for ci in 0..n {
                        let bt = to_f32(b[b_base + ci * sb[1]]);
                        let bs = to_f32(b[b_base + (ci + n) * sb[1]]);
                        let t_row = &a[a_base + ci * sa[1]..a_base + ci * sa[1] + time];
                        let s_row = &a[a_base + (ci + n) * sa[1]..a_base + (ci + n) * sa[1] + time];
                        for (&av_t, &av_s) in t_row.iter().zip(s_row) {
                            let tv = (to_f32(av_t) + bt).tanh();
                            let sv = 1.0f32 / (1.0f32 + (-(to_f32(av_s) + bs)).exp());
                            out.push(from_f32(tv * sv));
                        }
                    }
                }
            } else {
                for bi in 0..batch {
                    let bb = if b_batch == 1 { 0 } else { bi };
                    for ci in 0..n {
                        let cb_t = if b_ch == 1 { 0 } else { ci };
                        let cb_s = if b_ch == 1 { 0 } else { ci + n };
                        for ti in 0..time {
                            let tb = if b_time == 1 { 0 } else { ti };
                            let av_t = to_f32(a[oa + bi * sa[0] + ci * sa[1] + ti * sa[2]]);
                            let bv_t = to_f32(b[ob + bb * sb[0] + cb_t * sb[1] + tb * sb[2]]);
                            let av_s = to_f32(a[oa + bi * sa[0] + (ci + n) * sa[1] + ti * sa[2]]);
                            let bv_s = to_f32(b[ob + bb * sb[0] + cb_s * sb[1] + tb * sb[2]]);
                            let tv = (av_t + bv_t).tanh();
                            let sv = 1.0f32 / (1.0f32 + (-(av_s + bv_s)).exp());
                            out.push(from_f32(tv * sv));
                        }
                    }
                }
            }
            out
        }

        let out_storage = match (s1, s2) {
            (candle_core::CpuStorage::F32(a), candle_core::CpuStorage::F32(b)) => {
                candle_core::CpuStorage::F32(eval(
                    a,
                    oa,
                    sa,
                    b,
                    ob,
                    sb,
                    batch,
                    n,
                    time,
                    b_batch,
                    b_ch,
                    b_time,
                    |v| v,
                    |v| v,
                ))
            }
            (candle_core::CpuStorage::F16(a), candle_core::CpuStorage::F16(b)) => {
                candle_core::CpuStorage::F16(eval(
                    a,
                    oa,
                    sa,
                    b,
                    ob,
                    sb,
                    batch,
                    n,
                    time,
                    b_batch,
                    b_ch,
                    b_time,
                    half::f16::to_f32,
                    half::f16::from_f32,
                ))
            }
            (candle_core::CpuStorage::BF16(a), candle_core::CpuStorage::BF16(b)) => {
                candle_core::CpuStorage::BF16(eval(
                    a,
                    oa,
                    sa,
                    b,
                    ob,
                    sb,
                    batch,
                    n,
                    time,
                    b_batch,
                    b_ch,
                    b_time,
                    half::bf16::to_f32,
                    half::bf16::from_f32,
                ))
            }
            (candle_core::CpuStorage::F64(a), candle_core::CpuStorage::F64(b)) => {
                let mut out = Vec::with_capacity(batch * n * time);
                for bi in 0..batch {
                    let bb = if b_batch == 1 { 0 } else { bi };
                    for ci in 0..n {
                        let cb_t = if b_ch == 1 { 0 } else { ci };
                        let cb_s = if b_ch == 1 { 0 } else { ci + n };
                        for ti in 0..time {
                            let tb = if b_time == 1 { 0 } else { ti };
                            let av_t = a[oa + bi * sa[0] + ci * sa[1] + ti * sa[2]];
                            let bv_t = b[ob + bb * sb[0] + cb_t * sb[1] + tb * sb[2]];
                            let av_s = a[oa + bi * sa[0] + (ci + n) * sa[1] + ti * sa[2]];
                            let bv_s = b[ob + bb * sb[0] + cb_s * sb[1] + tb * sb[2]];
                            let tv = (av_t + bv_t).tanh();
                            let sv = 1.0f64 / (1.0f64 + (-(av_s + bv_s)).exp());
                            out.push(tv * sv);
                        }
                    }
                }
                candle_core::CpuStorage::F64(out)
            }
            _ => {
                return Err(candle_core::Error::UnsupportedDTypeForOp(
                    s1.dtype(),
                    self.name(),
                ));
            }
        };
        Ok((out_storage, out_shape))
    }
}

fn fused_tanh_sigmoid_multiply(x_in: &Tensor, n_channels: usize) -> Result<Tensor> {
    if x_in.device().is_cpu() {
        return Ok(x_in.apply_op1_no_bwd(&FusedUnconditionedGate { n_channels })?);
    }
    let x_tanh = x_in.narrow(1, 0, n_channels)?.tanh()?;
    let x_sig = candle_nn::ops::sigmoid(&x_in.narrow(1, n_channels, n_channels)?)?;
    Ok(x_tanh.mul(&x_sig)?)
}

/// Fused add tanh-sigmoid multiply (matches Python commons.fused_add_tanh_sigmoid_multiply)
/// Python: in_act = a + b (broadcast), then tanh(in_act[:n]) * sigmoid(in_act[n:])
/// Note: this is NOT the same as tanh(a[:n])*sigmoid(a[n:]) + tanh(b[:n])*sigmoid(b[n:])
fn fused_add_tanh_sigmoid_multiply(
    a: &Tensor,
    b: &Tensor,
    n_channels: usize,
    _broadcast_time: bool,
) -> Result<Tensor> {
    if a.device().is_cpu() && b.device().is_cpu() && a.dtype() == b.dtype() {
        return Ok(a.apply_op2_no_bwd(b, &FusedAddTanhSigmoidMultiply { n_channels })?);
    }
    // b may be [batch, 2*n_channels, 1] while a is [batch, 2*n_channels, time] — broadcast_add handles this
    let in_act = a.broadcast_add(b)?;
    let t_act = in_act.narrow(1, 0, n_channels)?.tanh()?;
    let s_act = candle_nn::ops::sigmoid(&in_act.narrow(1, n_channels, n_channels)?)?;
    Ok(t_act.mul(&s_act)?)
}

/// Residual Coupling Layer for Normalizing Flow
#[derive(Debug, Clone)]
pub struct ResidualCouplingLayer {
    pre: Conv1dWeightNorm,
    enc: WN,
    post: Conv1dWeightNorm,
    half_channels: usize,
    mean_only: bool,
}

impl ResidualCouplingLayer {
    /// Load from state dict
    pub fn load(
        state_dict: &StateDict,
        prefix: &str,
        device: &Device,
        mean_only: bool,
        dtype: DType,
    ) -> Result<Self> {
        // Load pre projection
        let pre = Self::load_conv(state_dict, &format!("{}.pre", prefix), device, dtype)?;

        // Load WN encoder
        let enc = WN::load(state_dict, &format!("{}.enc", prefix), device, dtype)?;

        // Load post projection
        let post = Self::load_conv(state_dict, &format!("{}.post", prefix), device, dtype)?;

        // Get half_channels from pre weight shape [out_channels, in_channels, kernel]
        let half_channels = pre.weight_v.dims()[1];

        Ok(Self {
            pre,
            enc,
            post,
            half_channels,
            mean_only,
        })
    }

    fn load_conv(
        state_dict: &StateDict,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Conv1dWeightNorm> {
        // Try weight_norm format first, fall back to regular weight
        if state_dict.contains(&format!("{}.weight_v", prefix)) {
            let weight_g = state_dict
                .get(&format!("{}.weight_g", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let weight_v = state_dict
                .get(&format!("{}.weight_v", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let bias = state_dict
                .get(&format!("{}.bias", prefix))
                .ok()
                .cloned()
                .map(|t| t.to_device(device).and_then(|t| t.to_dtype(dtype)))
                .transpose()?;

            let kernel_size = if weight_v.dims().len() >= 3 {
                weight_v.dims()[2]
            } else {
                1
            };
            let padding = (kernel_size - 1) / 2;

            Ok(Conv1dWeightNorm::new_with_cached(
                weight_g, weight_v, bias, 1, padding, 1,
            )?)
        } else {
            Conv1dWeightNorm::load_regular(state_dict, prefix, device, dtype)
        }
    }

    /// Forward pass
    pub fn forward(
        &self,
        x: &Tensor,
        x_mask: &Tensor,
        g: Option<&Tensor>,
        reverse: bool,
    ) -> Result<Tensor> {
        // Split input in half
        let x0 = x.narrow(1, 0, self.half_channels)?;
        let x1 = x.narrow(1, self.half_channels, x.dims()[1] - self.half_channels)?;

        // Transform x0 through WN
        let h = self.pre.forward(&x0)?;
        let h = h.broadcast_mul(x_mask)?;
        let h = self.enc.forward(&h, x_mask, g)?;

        let mut stats = self.post.forward(&h)?;
        stats = stats.broadcast_mul(x_mask)?;

        let (m, logs) = if !self.mean_only {
            // Check if stats has enough channels for both m and logs
            let stat_channels = stats.dims()[1];
            if stat_channels >= self.half_channels * 2 {
                let m = stats.narrow(1, 0, self.half_channels)?;
                let logs = stats.narrow(1, self.half_channels, self.half_channels)?;
                (m, logs)
            } else {
                // Post already reduced to single-channel output
                let m = stats;
                let zeros = Tensor::zeros_like(&m)?;
                (m, zeros)
            }
        } else {
            let m = stats;
            let zeros = Tensor::zeros_like(&m)?;
            (m, zeros)
        };

        if !reverse {
            // Forward: x1 = m + x1 * exp(logs)
            let exp_logs = logs.exp()?;
            let x1_new = x1.broadcast_mul(&exp_logs)?;
            let x1_new = x1_new.add(&m)?;
            Ok(Tensor::cat(&[&x0, &x1_new], 1)?)
        } else {
            // Inverse: x1 = (x1 - m) * exp(-logs)
            let neg_logs = logs.neg()?;
            let exp_neg_logs = neg_logs.exp()?;
            let x1_new = x1.sub(&m)?;
            let x1_new = x1_new.broadcast_mul(&exp_neg_logs)?;
            Ok(Tensor::cat(&[&x0, &x1_new], 1)?)
        }
    }
}

/// Residual Coupling Block (stack of coupling layers)
#[derive(Debug, Clone)]
pub struct ResidualCouplingBlock {
    layers: Vec<ResidualCouplingLayer>,
    flip_indices: Option<Tensor>,
}

impl ResidualCouplingBlock {
    /// Load from state dict
    pub fn load(
        state_dict: &StateDict,
        prefix: &str,
        device: &Device,
        n_layers: usize,
        dtype: DType,
    ) -> Result<Self> {
        let key_prefix = format!("{prefix}.");
        let mut indices: Vec<usize> = state_dict
            .keys()
            .filter_map(|key| {
                let suffix = key.strip_prefix(&key_prefix)?;
                let index = suffix
                    .strip_suffix(".pre.weight")
                    .or_else(|| suffix.strip_suffix(".pre.weight_v"))?;
                index.parse().ok()
            })
            .collect();
        indices.sort_unstable();
        indices.dedup();
        if indices.len() != n_layers {
            return Err(Error::ModelLoadError(format!(
                "{prefix}: expected {n_layers} coupling layers, found {}",
                indices.len()
            )));
        }
        let layers: Vec<ResidualCouplingLayer> = indices
            .into_iter()
            .map(|i| {
                ResidualCouplingLayer::load(
                    state_dict,
                    &format!("{prefix}.{i}"),
                    device,
                    false,
                    dtype,
                )
            })
            .collect::<Result<_>>()?;

        let flip_indices = layers
            .first()
            .map(|layer| {
                let channels = layer.half_channels * 2;
                let rev: Vec<u32> = (0..channels).rev().map(|i| i as u32).collect();
                Tensor::from_vec(rev, channels, device)
            })
            .transpose()?;

        Ok(Self {
            layers,
            flip_indices,
        })
    }

    /// Forward pass through the block
    pub fn forward(
        &self,
        x: &Tensor,
        x_mask: &Tensor,
        g: Option<&Tensor>,
        reverse: bool,
    ) -> Result<Tensor> {
        let mut x = x.clone();

        if !reverse {
            // Forward direction
            for layer in &self.layers {
                x = layer.forward(&x, x_mask, g, false)?;
                x = self.flip(&x)?;
            }
        } else {
            // Inverse direction (reverse order, reverse operations)
            for layer in self.layers.iter().rev() {
                x = self.flip(&x)?;
                x = layer.forward(&x, x_mask, g, true)?;
            }
        }

        Ok(x)
    }

    fn flip(&self, x: &Tensor) -> Result<Tensor> {
        // Flip along channel dimension, reusing pre-uploaded index tensor when matching
        let channels = x.dims()[1];
        if let Some(indices) = &self.flip_indices
            && indices.dims() == [channels]
            && indices.device().same_device(x.device())
        {
            return Ok(x.index_select(indices, 1)?);
        }
        let indices: Vec<u32> = (0..channels).rev().map(|i| i as u32).collect();
        let indices_tensor = Tensor::from_vec(indices, channels, x.device())?;
        Ok(x.index_select(&indices_tensor, 1)?)
    }
}

#[cfg(test)]
mod tests;
