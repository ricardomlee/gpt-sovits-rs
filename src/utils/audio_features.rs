//! Audio feature extraction utilities
//!
//! Provides spectrogram extraction from raw audio samples,
//! used for processing reference audio in voice cloning.
//!
//! STFT extraction matches the Python GPT-SoVITS implementation:
//! - center=False with reflect padding: pad((n_fft-hop)/2, (n_fft-hop)/2)
//! - Hann window
//! - Magnitude: sqrt(re^2 + im^2 + 1e-8)

use crate::{Error, Result};
use candle_core::{Device, Tensor};
use rustfft::{FftPlanner, num_complex::Complex};

/// Spectrogram extractor matching Python's spectrogram_torch
pub struct SpectrogramExtractor {
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    mel_basis: Vec<f32>,
    window: Vec<f32>,
    torch_stft: bool,
}

impl SpectrogramExtractor {
    /// Create with GPT-SoVITS default parameters
    pub fn new(sample_rate: u32, n_fft: usize, hop_length: usize, n_mels: usize) -> Self {
        let mel_basis = create_mel_basis(sample_rate as f32, n_fft, n_mels);
        let window = create_hann_window(n_fft);

        Self {
            n_fft,
            hop_length,
            n_mels,
            mel_basis,
            window,
            torch_stft: false,
        }
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    pub(crate) fn torch_stft(n_fft: usize, hop_length: usize) -> Self {
        let scale = std::f32::consts::TAU / n_fft as f32;
        Self {
            n_fft,
            hop_length,
            n_mels: 0,
            mel_basis: Vec::new(),
            window: (0..n_fft)
                .map(|i| 0.5 - 0.5 * (i as f32 * scale).cos())
                .collect(),
            torch_stft: true,
        }
    }

    /// Periodic Hann and area-normalized Slaney filters. The reference rate
    /// is 24 kHz for BigVGAN and 32 kHz for the 48 kHz generator.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    pub(crate) fn flow_matching(sample_rate: u32) -> Self {
        let (fft, hop) = if sample_rate == 24_000 {
            (1024, 256)
        } else {
            (1280, 320)
        };
        let bins = fft / 2 + 1;
        let mut extractor = Self::torch_stft(fft, hop);
        extractor.n_mels = 100;
        extractor.mel_basis = vec![0.; bins * 100];
        let step = 6.4_f64.ln() / 27.;
        let max_mel = 15. + (sample_rate as f64 / 2000.).ln() / step;
        let hz = |i: usize| {
            let m = i as f64 * max_mel / 101.;
            if m < 15. {
                m * 200. / 3.
            } else {
                1000. * (step * (m - 15.)).exp()
            }
        };
        for (m, row) in extractor.mel_basis.chunks_exact_mut(bins).enumerate() {
            let (left, center, right) = (hz(m), hz(m + 1), hz(m + 2));
            for (i, value) in row.iter_mut().enumerate() {
                let f = i as f64 * sample_rate as f64 / fft as f64;
                let rise = (f - left) / (center - left);
                let fall = (right - f) / (right - center);
                *value = (rise.min(fall).max(0.) * 2. / (right - left)) as f32;
            }
        }
        extractor
    }

    /// Extract mel spectrogram: STFT → magnitude → mel filterbank → log compression
    /// Returns [n_mels, n_frames] tensor
    pub fn extract(&self, audio: &[f32], device: &Device) -> Result<Tensor> {
        let spec = self.extract_spectrogram(audio, device)?;

        // Apply mel filterbank: [n_mels, n_bins] @ [n_bins, n_frames] → [n_mels, n_frames]
        let n_bins = self.n_fft / 2 + 1;
        let n_frames = spec.dims()[1];
        let spec_flat: Vec<f32> = spec.flatten_all()?.to_vec1()?;

        let mut mel_spec = vec![0.0f32; self.n_mels * n_frames];
        for mel_idx in 0..self.n_mels {
            for frame_idx in 0..n_frames {
                let mut sum = 0.0f32;
                for bin in 0..n_bins {
                    sum += self.mel_basis[mel_idx * n_bins + bin]
                        * spec_flat[bin * n_frames + frame_idx];
                }
                mel_spec[mel_idx * n_frames + frame_idx] = sum;
            }
        }

        // Log compression: log(max(mel, 1e-5))
        for val in &mut mel_spec {
            *val = (*val).max(1e-5).ln();
        }

        Tensor::from_vec(mel_spec, (self.n_mels, n_frames), device).map_err(|e| {
            Error::AudioError(format!("Failed to create mel spectrogram tensor: {}", e))
        })
    }

    /// Extract mel spectrogram as [1, n_mels, time] for model input
    pub fn extract_batched(&self, audio: &[f32], device: &Device) -> Result<Tensor> {
        let mel = self.extract(audio, device)?;
        mel.unsqueeze(0)
            .map_err(|e| Error::AudioError(format!("Failed to batch mel spectrogram: {}", e)))
    }

    /// Extract raw STFT magnitude spectrum [n_bins, time]
    /// Matches Python's spectrogram_torch exactly:
    /// - Reflect padding: pad((n_fft-hop)/2, (n_fft-hop)/2)
    /// - Hann window, center=False
    /// - Magnitude: sqrt(re^2 + im^2 + 1e-8)
    pub fn extract_spectrogram(&self, audio: &[f32], device: &Device) -> Result<Tensor> {
        let n_fft = self.n_fft;
        let hop = self.hop_length;

        if n_fft < 2 || hop == 0 || hop > n_fft {
            return Err(Error::AudioError(
                "STFT requires n_fft >= 2 and hop_length in 1..=n_fft".into(),
            ));
        }
        // Reflect padding: pad((n_fft-hop)/2, (n_fft-hop)/2)
        let pad = (n_fft - hop) / 2;
        let minimum = n_fft - 2 * pad;
        if audio.len() < minimum {
            return Err(Error::AudioError(format!(
                "Reference audio is too short for STFT: {} samples; need at least {minimum}",
                audio.len()
            )));
        }
        let padded = reflect_pad(audio, pad, self.torch_stft);

        let n_frames = (padded.len() - n_fft) / hop + 1;
        let n_bins = n_fft / 2 + 1;
        let mut magnitudes = vec![0.0f32; n_frames * n_bins];

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut fft_buf = vec![Complex::new(0.0f32, 0.0); n_fft];

        for frame_idx in 0..n_frames {
            let start = frame_idx * hop;

            // Frame count guarantees a full window, including the last frame.
            for i in 0..n_fft {
                fft_buf[i] = Complex::new(padded[start + i] * self.window[i], 0.0);
            }

            // FFT
            fft.process(&mut fft_buf);

            // Store in bin-major order: magnitudes[bin * n_frames + frame_idx]
            // so that Tensor::from_vec with shape (n_bins, n_frames) is correct.
            for bin in 0..n_bins {
                let re = fft_buf[bin].re;
                let im = fft_buf[bin].im;
                magnitudes[bin * n_frames + frame_idx] = (re * re + im * im + 1e-8).sqrt();
            }
        }

        // Create tensor: [n_bins, n_frames] — data is stored bin-major
        Tensor::from_vec(magnitudes, (n_bins, n_frames), device)
            .map_err(|e| Error::AudioError(format!("Failed to create spectrogram tensor: {}", e)))
    }

    /// Extract STFT magnitude as [1, n_bins, time] for model input
    pub fn extract_spectrogram_batched(&self, audio: &[f32], device: &Device) -> Result<Tensor> {
        let spec = self.extract_spectrogram(audio, device)?;
        spec.unsqueeze(0)
            .map_err(|e| Error::AudioError(format!("Failed to batch spectrogram: {}", e)))
    }
}

/// Reflect padding: mirrors the signal at boundaries
/// Python: F.pad(y.unsqueeze(1), (pad, pad), mode="reflect")
fn reflect_pad(audio: &[f32], pad: usize, torch_stft: bool) -> Vec<f32> {
    let len = audio.len();
    if len <= pad {
        // Fallback to zero padding if audio is too short
        let mut buf = vec![0.0f32; pad + len + pad];
        buf[pad..pad + len].copy_from_slice(audio);
        return buf;
    }

    let mut buf = Vec::with_capacity(pad + len + pad);

    // Left reflect: mirror from [pad..0]
    for i in (0..pad).rev() {
        buf.push(audio[i + 1]);
    }

    // Original audio
    buf.extend_from_slice(audio);

    let tail = &audio[len - 1 - pad..len - 1];
    if torch_stft {
        buf.extend(tail.iter().rev());
    } else {
        // Retain the original v2 reference features.
        buf.extend_from_slice(tail);
    }

    buf
}

/// Backwards compatibility alias
#[deprecated(since = "0.2.0", note = "use SpectrogramExtractor instead")]
pub type MelExtractor = SpectrogramExtractor;

/// Create Hann window
fn create_hann_window(length: usize) -> Vec<f32> {
    (0..length)
        .map(|i| {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (length - 1) as f64).cos() as f32)
        })
        .collect()
}

/// Create mel filterbank matrix
fn create_mel_basis(sample_rate: f32, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let f_min = 0.0f32;
    let f_max = sample_rate / 2.0;

    // Convert Hz to mel and back
    fn hz_to_mel(hz: f32) -> f32 {
        2595.0 * (1.0 + hz / 700.0).log10()
    }

    fn mel_to_hz(mel: f32) -> f32 {
        700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
    }

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);

    // Create mel center points (evenly spaced in mel domain)
    let mel_points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32)
        .collect();

    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();

    // Convert to FFT bin indices
    let bin_points: Vec<f32> = hz_points
        .iter()
        .map(|&hz| (hz * n_fft as f32 / sample_rate).floor())
        .collect();

    // Create filterbank
    let mut mel_basis = vec![0.0f32; n_mels * n_bins];

    for m in 1..=n_mels {
        let prev = bin_points[m - 1] as usize;
        let center = bin_points[m] as usize;
        let next = bin_points[m + 1] as usize;

        // Rising edge
        for bin in prev..center.min(n_bins) {
            let weight = if center > prev {
                (bin as f32 - prev as f32) / (center as f32 - prev as f32)
            } else {
                0.0
            };
            mel_basis[(m - 1) * n_bins + bin] = weight;
        }

        // Falling edge
        for bin in center..next.min(n_bins) {
            let weight = if next > center {
                (next as f32 - bin as f32) / (next as f32 - center as f32)
            } else {
                0.0
            };
            mel_basis[(m - 1) * n_bins + bin] = weight;
        }
    }

    mel_basis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_matching_uses_periodic_hann_and_right_reflection() -> Result<()> {
        let x = [0., 1., 2., 3., 4.];
        assert_eq!(
            reflect_pad(&x, 2, true),
            [2., 1., 0., 1., 2., 3., 4., 3., 2.]
        );
        assert_eq!(
            reflect_pad(&x, 2, false),
            [2., 1., 0., 1., 2., 3., 4., 2., 3.]
        );
        let v3 = SpectrogramExtractor::flow_matching(24_000);
        assert_eq!(v3.extract(&vec![0.; 2560], &Device::Cpu)?.dims(), [100, 10]);
        let extractor = SpectrogramExtractor::flow_matching(32_000);
        assert_eq!(extractor.window[640], 1.);
        assert!(extractor.window[1279] > 0.);
        let mel = extractor.extract(&vec![0.; 3200], &Device::Cpu)?;
        assert_eq!(mel.dims(), [100, 10]);
        assert!(
            mel.flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|&x| x == 1e-5f32.ln())
        );
        Ok(())
    }

    #[test]
    fn complete_stft_frames_match_a_direct_dft() -> Result<()> {
        for n_fft in [2, 3, 8, 9] {
            for hop in 1..=n_fft {
                let extractor = SpectrogramExtractor::new(32_000, n_fft, hop, 2);
                let pad = (n_fft - hop) / 2;
                let minimum = n_fft - 2 * pad;
                for len in [minimum, minimum + 1, n_fft * 2 + 1] {
                    let audio: Vec<f32> = (0..len).map(|i| (i as f32 * 0.7).sin()).collect();
                    let padded = reflect_pad(&audio, pad, false);
                    let actual = extractor
                        .extract_spectrogram(&audio, &Device::Cpu)?
                        .to_vec2::<f32>()?;
                    let n_frames = (padded.len() - n_fft) / hop + 1;
                    assert_eq!(actual.len(), n_fft / 2 + 1);
                    for (bin, magnitudes) in actual.iter().enumerate() {
                        assert_eq!(magnitudes.len(), n_frames);
                        for (frame, magnitude) in magnitudes.iter().enumerate() {
                            let (mut re, mut im) = (0f64, 0f64);
                            for i in 0..n_fft {
                                let value =
                                    f64::from(padded[frame * hop + i] * extractor.window[i]);
                                let phase =
                                    -std::f64::consts::TAU * (bin * i) as f64 / n_fft as f64;
                                re += value * phase.cos();
                                im += value * phase.sin();
                            }
                            let expected = (re * re + im * im + 1e-8).sqrt();
                            assert!(
                                (f64::from(*magnitude) - expected).abs() < 1e-5,
                                "n_fft={n_fft}, hop={hop}, len={len}, bin={bin}, frame={frame}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn short_audio_is_an_error_and_the_first_complete_frame_is_valid() {
        let extractor = SpectrogramExtractor::new(32_000, 2048, 640, 100);
        for len in [0, 1, 512, 639] {
            let result = extractor.extract_spectrogram(&vec![0.0; len], &Device::Cpu);
            assert!(matches!(result, Err(Error::AudioError(_))), "{len}");
        }
        for len in [640, 704, 705, 2048] {
            let spectrum = extractor
                .extract_spectrogram(&vec![0.0; len], &Device::Cpu)
                .unwrap();
            assert_eq!(spectrum.dim(0).unwrap(), 1025);
            assert!(spectrum.dim(1).unwrap() > 0);
        }
    }

    #[test]
    fn invalid_stft_dimensions_return_errors() {
        for (n_fft, hop) in [(0, 1), (1, 1), (2048, 0), (2048, 2049)] {
            let extractor = SpectrogramExtractor::new(32_000, n_fft, hop, 100);
            assert!(matches!(
                extractor.extract_spectrogram(&[0.0; 4096], &Device::Cpu),
                Err(Error::AudioError(_))
            ));
        }
    }
}
