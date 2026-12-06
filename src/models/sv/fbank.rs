//! Kaldi-compatible log-mel filterbank feature extraction for ERes2NetV2.
//!
//! Matches upstream `GPT_SoVITS/eres2net/kaldi.py`:
//! `fbank(wav, num_mel_bins=80, sample_frequency=16000, dither=0)` with
//! default Kaldi settings (`frame_length=25ms`, `frame_shift=10ms`,
//! `snip_edges=True`, `remove_dc_offset=True`, `preemphasis_coefficient=0.97`,
//! `window_type="povey"`, `round_to_power_of_two=True`, `low_freq=20Hz`,
//! `high_freq=8000Hz`, `use_power=True`, `use_log_fbank=True`).

use crate::{Error, Result};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::f64::consts::PI;

pub(crate) const SAMPLE_RATE: u32 = 16_000;
pub(crate) const NUM_MEL_BINS: usize = 80;
pub(crate) const WINDOW_SIZE: usize = 400; // 25 ms @ 16 kHz
pub(crate) const WINDOW_SHIFT: usize = 160; // 10 ms @ 16 kHz
const PADDED_WINDOW_SIZE: usize = 512; // next power of 2 >= 400
const NUM_FFT_BINS: usize = PADDED_WINDOW_SIZE / 2; // 256 (Nyquist bin has weight 0)
const PREEMPHASIS: f32 = 0.97;
const LOW_FREQ: f64 = 20.0;
const HIGH_FREQ: f64 = 8_000.0;

#[inline]
fn mel_scale(freq: f64) -> f64 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

fn povey_window() -> [f32; WINDOW_SIZE] {
    let mut window = [0.0f32; WINDOW_SIZE];
    let denom = (WINDOW_SIZE - 1) as f64;
    for (i, slot) in window.iter_mut().enumerate() {
        // PyTorch `torch.hann_window(window_size, periodic=False).pow(0.85)`.
        let hann = (0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos()).max(0.0);
        *slot = (hann as f32).powf(0.85);
    }
    window
}

struct MelFilter {
    start_bin: usize,
    weights: Vec<f32>,
}

fn build_mel_filters() -> Vec<MelFilter> {
    let mel_low = mel_scale(LOW_FREQ);
    let mel_high = mel_scale(HIGH_FREQ);
    let mel_delta = (mel_high - mel_low) / (NUM_MEL_BINS + 1) as f64;
    let fft_bin_width = SAMPLE_RATE as f64 / PADDED_WINDOW_SIZE as f64;

    let fft_mels: Vec<f64> = (0..NUM_FFT_BINS)
        .map(|k| mel_scale(k as f64 * fft_bin_width))
        .collect();

    let mut filters = Vec::with_capacity(NUM_MEL_BINS);
    for bin in 0..NUM_MEL_BINS {
        let left_mel = mel_low + bin as f64 * mel_delta;
        let center_mel = mel_low + (bin + 1) as f64 * mel_delta;
        let right_mel = mel_low + (bin + 2) as f64 * mel_delta;

        let mut start_bin = None;
        let mut weights = Vec::new();
        for (k, &mel) in fft_mels.iter().enumerate() {
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let w = up.min(down).max(0.0) as f32;
            if w > 0.0 {
                if start_bin.is_none() {
                    start_bin = Some(k);
                }
                weights.push(w);
            } else if start_bin.is_some() {
                break;
            }
        }
        filters.push(MelFilter {
            start_bin: start_bin.unwrap_or(0),
            weights,
        });
    }
    filters
}

/// Extract Kaldi 80-bin log-mel filterbank features from mono 16 kHz audio.
///
/// Returns `(flat_features, num_frames)` in row-major `[num_frames, 80]` layout.
pub(crate) fn extract_kaldi_fbank_16k(samples: &[f32]) -> Result<(Vec<f32>, usize)> {
    if samples.len() < WINDOW_SIZE {
        return Err(Error::AudioError(format!(
            "Reference audio is too short for SV FBank: got {} samples at 16 kHz, need at least {WINDOW_SIZE}",
            samples.len()
        )));
    }

    let num_frames = 1 + (samples.len() - WINDOW_SIZE) / WINDOW_SHIFT;
    let window = povey_window();
    let filters = build_mel_filters();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(PADDED_WINDOW_SIZE);

    let mut frame_buf = [0.0f32; WINDOW_SIZE];
    let mut fft_buf = [Complex32::new(0.0, 0.0); PADDED_WINDOW_SIZE];
    let mut power = [0.0f32; NUM_FFT_BINS];
    let mut features = vec![0.0f32; num_frames * NUM_MEL_BINS];

    for frame_idx in 0..num_frames {
        let start = frame_idx * WINDOW_SHIFT;
        let slice = &samples[start..start + WINDOW_SIZE];

        // 1. Remove per-frame DC offset.
        let mean = slice.iter().copied().sum::<f32>() / WINDOW_SIZE as f32;
        for (dst, &src) in frame_buf.iter_mut().zip(slice.iter()) {
            *dst = src - mean;
        }

        // 2. Pre-emphasis with left replicate padding:
        //    x[0] -= 0.97 * x[0]; x[j] -= 0.97 * x[j - 1]
        for j in (1..WINDOW_SIZE).rev() {
            frame_buf[j] -= PREEMPHASIS * frame_buf[j - 1];
        }
        frame_buf[0] -= PREEMPHASIS * frame_buf[0];

        // 3. Apply Povey window and zero-pad to 512.
        for j in 0..WINDOW_SIZE {
            fft_buf[j] = Complex32::new(frame_buf[j] * window[j], 0.0);
        }
        for slot in &mut fft_buf[WINDOW_SIZE..PADDED_WINDOW_SIZE] {
            *slot = Complex32::new(0.0, 0.0);
        }

        // 4. FFT power spectrum (bins 0..256; Nyquist bin 256 has zero mel weight).
        fft.process(&mut fft_buf);
        for k in 0..NUM_FFT_BINS {
            let c = fft_buf[k];
            power[k] = c.re * c.re + c.im * c.im;
        }

        // 5. Triangular mel filterbank + log with f32::EPSILON floor.
        let row = &mut features[frame_idx * NUM_MEL_BINS..(frame_idx + 1) * NUM_MEL_BINS];
        for (bin, filter) in filters.iter().enumerate() {
            let mut energy = 0.0f32;
            for (offset, &w) in filter.weights.iter().enumerate() {
                energy += power[filter.start_bin + offset] * w;
            }
            row[bin] = energy.max(f32::EPSILON).ln();
        }
    }

    Ok((features, num_frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_audio_shorter_than_one_frame() {
        let err = extract_kaldi_fbank_16k(&vec![0.0; WINDOW_SIZE - 1]).unwrap_err();
        assert!(matches!(err, Error::AudioError(_)));
        assert!(err.to_string().contains("too short"));
    }

    #[test]
    fn produces_expected_frame_count_and_finite_values() {
        let samples: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.25)
            .collect();
        let (feats, frames) = extract_kaldi_fbank_16k(&samples).unwrap();
        // 1 + (16000 - 400) / 160 = 98 frames
        assert_eq!(frames, 98);
        assert_eq!(feats.len(), frames * NUM_MEL_BINS);
        assert!(feats.iter().all(|v| v.is_finite()));

        // A 440 Hz tone should peak near mel bin ~14 (not bin 0 or bin 79).
        let mid_row = &feats[49 * NUM_MEL_BINS..50 * NUM_MEL_BINS];
        let peak_bin = mid_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!(
            (10..=20).contains(&peak_bin),
            "unexpected 440 Hz peak mel bin: {peak_bin}"
        );
    }

    #[test]
    fn silence_uses_epsilon_log_floor() {
        let (feats, frames) = extract_kaldi_fbank_16k(&vec![0.0; WINDOW_SIZE]).unwrap();
        assert_eq!(frames, 1);
        let expected = f32::EPSILON.ln();
        for &val in &feats {
            assert!((val - expected).abs() < 1e-6);
        }
    }
}
