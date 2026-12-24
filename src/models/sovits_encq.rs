//! Encoder Q - Inference-time encoder for reference audio
//!
//! EncQ processes mel spectrograms from reference audio to produce
//! distribution parameters (m, logs) for the flow/decoder.
//!
//! Architecture: WaveNet-style encoder
//! - pre: Conv1d [192, 1025, 1] → projects 1025 mel bins to 192 channels
//! - enc: WaveNet with 16 layers, cond_layer for speaker embedding
//! - proj: Conv1d [384, 192, 1] → outputs m (192) + logs (192)

use crate::Result;
use crate::models::sovits_encp::sequence_mask;
use crate::models::sovits_flow::WN;
use crate::utils::{Conv1dWeightNorm, StateDict};
use candle_core::{DType, Device, Module, Tensor};

/// Encoder Q - processes reference audio mel spectrogram
#[derive(Debug, Clone)]
pub struct EncQ {
    pre: Conv1dWeightNorm,
    enc: WN,
    proj: candle_nn::Conv1d,
    out_channels: usize,
}

impl EncQ {
    /// Load EncQ from state dict
    pub fn load(
        state_dict: &StateDict,
        device: &Device,
        _hidden_channels: usize,
        out_channels: usize,
        dtype: DType,
    ) -> Result<Self> {
        let pre = Conv1dWeightNorm::load_regular(state_dict, "enc_q.pre", device, dtype)?;
        let enc = WN::load(state_dict, "enc_q.enc", device, dtype)?;
        let proj = state_dict.load_candle_conv1d("enc_q.proj", false, device, dtype)?;

        Ok(Self {
            pre,
            enc,
            proj,
            out_channels,
        })
    }

    /// Forward pass
    /// mel_spec: [batch, 1025, seq_len]
    /// g: optional speaker embedding [batch, 512, 1]
    /// Returns: (m, logs, mask) where m and logs are [batch, out_channels, seq_len]
    pub fn forward(
        &self,
        mel_spec: &Tensor,
        g: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let device = mel_spec.device();
        let seq_len = mel_spec.dims()[2];
        let batch = mel_spec.dims()[0];

        let lengths = vec![seq_len as i64; batch];
        let mask = sequence_mask(&lengths, seq_len as i64, device)?;
        let mask_expanded = mask.unsqueeze(1)?;

        let x = self.pre.forward(mel_spec)?.broadcast_mul(&mask_expanded)?;
        let h = self.enc.forward(&x, &mask_expanded, g)?;
        let stats = self.proj.forward(&h)?.broadcast_mul(&mask_expanded)?;

        let m = stats.narrow(1, 0, self.out_channels)?;
        let logs = stats
            .narrow(1, self.out_channels, self.out_channels)?
            .clamp(-5.0, 2.0)?;

        Ok((m, logs, mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn enc_q_reuses_shared_wavenet_and_clamps_posterior_log_scale() -> Result<()> {
        let device = &Device::Cpu;
        let weights = StateDict::new(HashMap::from([
            (
                "enc_q.pre.weight".into(),
                Tensor::new(&[[[1.0f32]]], device)?,
            ),
            (
                "enc_q.enc.in_layers.0.weight_g".into(),
                Tensor::new(&[[[0.5f32]], [[-0.75]]], device)?.abs()?,
            ),
            (
                "enc_q.enc.in_layers.0.weight_v".into(),
                Tensor::new(&[[[0.5f32]], [[-0.75]]], device)?,
            ),
            (
                "enc_q.enc.res_skip_layers.0.weight_g".into(),
                Tensor::new(&[[[1.0f32]]], device)?,
            ),
            (
                "enc_q.enc.res_skip_layers.0.weight_v".into(),
                Tensor::new(&[[[1.0f32]]], device)?,
            ),
            (
                "enc_q.enc.cond_layer.weight_g".into(),
                Tensor::new(&[[[0.3f32]], [[-0.2]]], device)?.abs()?,
            ),
            (
                "enc_q.enc.cond_layer.weight_v".into(),
                Tensor::new(&[[[0.3f32]], [[-0.2]]], device)?,
            ),
            (
                "enc_q.proj.weight".into(),
                Tensor::new(&[[[2.0f32]], [[10.0]]], device)?,
            ),
            (
                "enc_q.proj.bias".into(),
                Tensor::new(&[0.25f32, 3.0], device)?,
            ),
        ]));

        let enc_q = EncQ::load(&weights, device, 1, 1, DType::F32)?;
        let mel = Tensor::new(&[[[1.2f32, -2.0]]], device)?;
        let g = Tensor::new(&[[[0.5f32]]], device)?;
        let (m, logs, mask) = enc_q.forward(&mel, Some(&g))?;
        assert_eq!(m.dims(), &[1, 1, 2]);
        assert_eq!(logs.dims(), &[1, 1, 2]);
        assert_eq!(mask.to_vec2::<f32>()?, [[1.0, 1.0]]);

        // Shared WN gate adds x_in + g_proj before splitting into tanh / sigmoid.
        let gate = |x: f32| {
            let a = 0.5 * x + 0.3 * 0.5;
            let b = -0.75 * x - 0.2 * 0.5;
            a.tanh() / (1.0 + (-b).exp())
        };
        let expected_m = [2.0 * gate(1.2) + 0.25, 2.0 * gate(-2.0) + 0.25];
        let expected_logs = [
            (10.0 * gate(1.2) + 3.0).clamp(-5.0, 2.0),
            (10.0 * gate(-2.0) + 3.0).clamp(-5.0, 2.0),
        ];
        for (actual, expected) in m
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip(expected_m)
        {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
        for (actual, expected) in logs
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip(expected_logs)
        {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
        Ok(())
    }
}
