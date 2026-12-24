//! Text/audio embeddings, BERT alignment, positional offsets and attention masks.

use super::GPTModel;
use crate::utils::weights::token_ids_row;
use crate::{Error, Result};
use candle_core::Tensor;

pub(super) fn required_kv_len(prefix_len: usize, max_new_tokens: usize) -> Result<usize> {
    prefix_len
        .checked_add(max_new_tokens)
        .ok_or_else(|| Error::ConfigError("KV capacity calculation overflowed".into()))
}

pub(super) fn check_kv_capacity(
    prefix_len: usize,
    max_new_tokens: usize,
    max_kv_len: usize,
) -> Result<()> {
    let required = required_kv_len(prefix_len, max_new_tokens)?;
    if required > max_kv_len {
        return Err(Error::ConfigError(format!(
            "max_kv_len ({max_kv_len}) must be at least prefix length ({prefix_len}) + max_new_tokens ({max_new_tokens})"
        )));
    }
    Ok(())
}

impl GPTModel {
    pub(super) fn embed_phonemes(&self, phoneme_ids: &[usize]) -> Result<Tensor> {
        let ids = token_ids_row(
            phoneme_ids,
            self.text_embedding.dim(0)?,
            "text",
            &self.device,
        )?;
        self.lookup_tokens(&self.text_embedding, &ids, phoneme_ids.len())
    }

    pub(super) fn prepare_prefill(
        &self,
        conditioned_text: &Tensor,
        prompt_tokens: &[usize],
    ) -> Result<Tensor> {
        let text = self.add_sine_positional(conditioned_text, "text")?;
        if prompt_tokens.is_empty() {
            return Ok(text);
        }
        let ids = token_ids_row(
            prompt_tokens,
            self.audio_embedding.dim(0)?,
            "audio",
            &self.device,
        )?;
        let audio = self.lookup_tokens(&self.audio_embedding, &ids, prompt_tokens.len())?;
        let audio = self.add_sine_positional(&audio, "audio")?;
        Tensor::cat(&[&text, &audio], 1).map_err(Into::into)
    }

    /// English has zero BERT features before the learned projection, leaving its bias on every phone.
    pub(crate) fn project_zero_bert(&self, phones: usize) -> Result<Option<Tensor>> {
        let Some((_, bias)) = &self.bert_proj else {
            return Ok(None);
        };
        Ok(Some(bias.broadcast_as((1, phones, bias.dim(0)?))?))
    }

    /// Project and align raw BERT features to phone level.
    ///
    /// Takes raw BERT output [1, seq+2, 1024] (includes CLS/SEP), applies bert_proj,
    /// strips CLS/SEP, and expands to phone level via word2ph.
    /// Returns [1, n_phones, 512].
    ///
    /// Used by the inference pipeline to pre-align ref and target BERT features separately
    /// before concatenating them for joint GPT conditioning.
    pub fn project_and_align_bert(
        &self,
        bert_raw: &Tensor, // [1, seq_with_cls_sep, 1024]
        word2ph: &[usize],
        n_phones: usize,
    ) -> Result<Tensor> {
        let (proj_w, proj_b) = self
            .bert_proj
            .as_ref()
            .ok_or_else(|| Error::ModelLoadError("bert_proj not loaded".to_string()))?;

        let bert_raw = bert_raw.to_dtype(proj_w.dtype())?;
        let bert = if bert_raw.dims().len() == 3 && bert_raw.dims()[1] == 1024 {
            bert_raw.transpose(1, 2)?
        } else {
            bert_raw
        };
        let proj_w_3d = proj_w.t()?.unsqueeze(0)?;
        let projected = bert.matmul(&proj_w_3d)?;
        let projected = projected.broadcast_add(&proj_b.reshape((1, 1, proj_b.dims()[0]))?)?;
        self.align_bert_to_phonemes(&projected, n_phones, word2ph)
    }

    /// Align BERT features (including CLS/SEP) to phoneme sequence.
    ///
    /// Python's pipeline:
    ///   1. Extract BERT hidden states (char-level, includes CLS/SEP tokens)
    ///   2. Remove CLS (first) and SEP (last) tokens → bert_content[i] per char
    ///   3. Expand: repeat bert_content[i] word2ph[i] times
    ///
    /// When word2ph is provided: uses exact word2ph expansion (matches Python exactly).
    /// When word2ph is empty: falls back to nearest-neighbor interpolation.
    ///
    /// # Arguments
    /// * `projected` - BERT projected features [1, bert_seq, hidden] (including CLS/SEP)
    /// * `target_seq` - Target phoneme sequence length
    /// * `word2ph` - Per-character phoneme counts from G2P (empty → use nearest-neighbor)
    pub(super) fn align_bert_to_phonemes(
        &self,
        projected: &Tensor,
        target_seq: usize,
        word2ph: &[usize],
    ) -> Result<Tensor> {
        let bert_full_len = projected.dims()[1];

        // Strip CLS (index 0) and SEP (last index)
        let bert_content = if bert_full_len >= 2 {
            projected.narrow(1, 1, bert_full_len - 2)?
        } else {
            projected.clone()
        };
        let bert_len = bert_content.dims()[1];

        if bert_len == 0 {
            return Ok(projected.clone());
        }
        if target_seq == 0 {
            return bert_content
                .narrow(1, 0, 0)?
                .contiguous()
                .map_err(Into::into);
        }

        // Use word2ph expansion if provided and consistent with bert_content
        if !word2ph.is_empty() && word2ph.len() == bert_len {
            let total_phonemes: usize = word2ph.iter().sum();
            if total_phonemes == target_seq {
                let bert_content = bert_content.contiguous()?;
                let mut indices = Vec::with_capacity(target_seq);
                for (i, &count) in word2ph.iter().enumerate() {
                    indices.extend(std::iter::repeat_n(i as u32, count));
                }
                let index_tensor = Tensor::from_vec(indices, target_seq, bert_content.device())?;
                return bert_content
                    .index_select(&index_tensor, 1)
                    .map_err(Into::into);
            } else {
                tracing::debug!(
                    "word2ph sum={} != target_seq={}, falling back to nearest-neighbor",
                    total_phonemes,
                    target_seq
                );
            }
        } else if !word2ph.is_empty() {
            tracing::warn!(
                "word2ph len={} != bert_len={}, falling back to nearest-neighbor",
                word2ph.len(),
                bert_len
            );
        }

        // Fallback: nearest-neighbor interpolation from bert_len to target_seq
        if bert_len == target_seq {
            Ok(bert_content)
        } else if bert_len > target_seq {
            bert_content.narrow(1, 0, target_seq).map_err(|e| e.into())
        } else {
            let bert_content = bert_content.contiguous()?;
            let indices: Vec<u32> = (0..target_seq)
                .map(|i| ((i * bert_len / target_seq).min(bert_len - 1)) as u32)
                .collect();
            let index_tensor = Tensor::from_vec(indices, target_seq, bert_content.device())?;
            bert_content
                .index_select(&index_tensor, 1)
                .map_err(Into::into)
        }
    }

    /// Create hybrid attention mask matching Python's infer_panel:
    /// Hybrid attention mask matching Python's infer_panel:
    /// - Text→Text: bidirectional (no masking)
    /// - Text→Audio: BLOCKED (True in Python x_attn_mask_pad)
    /// - Audio→Text: allowed (no masking)
    /// - Audio→Audio: causal (block future j > i)
    pub(super) fn create_hybrid_mask(&self, text_seq: usize, total_seq: usize) -> Result<Tensor> {
        let mut mask = vec![0.0f32; total_seq * total_seq]; // 0 = allow, 1 = block

        for i in 0..text_seq {
            // Text positions: block attending to audio positions
            for j in text_seq..total_seq {
                mask[i * total_seq + j] = 1.0;
            }
        }
        for i in text_seq..total_seq {
            // Audio positions: block future audio
            for j in (i + 1)..total_seq {
                mask[i * total_seq + j] = 1.0;
            }
        }

        Ok(Tensor::from_vec(
            mask,
            (total_seq, total_seq),
            &self.device,
        )?)
    }

    /// Lookup token embeddings for a tensor of token IDs.
    /// Stays entirely on GPU via Tensor::embedding (no D2H transfer).
    /// ids: [batch, seq] (i64) → output: [batch, seq, hidden]
    pub(super) fn lookup_tokens(
        &self,
        embedding: &Tensor,
        ids: &Tensor,
        _seq: usize,
    ) -> Result<Tensor> {
        let orig_dims = ids.dims().to_vec();
        let hidden = embedding.dims()[1];
        // index_select (used internally by Tensor::embedding) requires 1D ids
        let ids_flat = ids
            .flatten_all()
            .map_err(|e| crate::Error::InferenceError(e.to_string()))?
            .to_dtype(candle_core::DType::U32)
            .map_err(|e| crate::Error::InferenceError(e.to_string()))?;
        let flat_emb = embedding
            .embedding(&ids_flat)
            .map_err(|e| crate::Error::InferenceError(e.to_string()))?;
        // Restore original batch/seq dims: [batch*seq, hidden] → [batch, seq, hidden]
        let mut out_dims = orig_dims;
        out_dims.push(hidden);
        flat_emb
            .reshape(out_dims)
            .map_err(|e| crate::Error::InferenceError(e.to_string()))
    }

    pub(super) fn lookup_audio_token(&self, token: usize) -> Result<Tensor> {
        if token >= self.audio_embedding.dim(0)? {
            return Err(Error::InferenceError(format!(
                "audio token {token} exceeds embedding vocabulary {}",
                self.audio_embedding.dim(0)?
            )));
        }
        self.audio_embedding
            .narrow(0, token, 1)?
            .unsqueeze(0)
            .map_err(Into::into)
    }

    /// Add sinusoidal positional encoding with learned alpha scaling
    pub(super) fn add_sine_positional(&self, x: &Tensor, kind: &str) -> Result<Tensor> {
        self.add_sine_positional_with_alpha(x, 0, kind)
    }

    /// Add sinusoidal positional encoding starting at a specific position offset
    pub(super) fn add_sine_positional_at(&self, x: &Tensor, start_pos: usize) -> Result<Tensor> {
        // New tokens during generation are audio tokens
        self.add_sine_positional_with_alpha(x, start_pos, "audio")
    }

    /// Add sinusoidal positional encoding with explicit alpha
    fn add_sine_positional_with_alpha(
        &self,
        x: &Tensor,
        start_pos: usize,
        kind: &str,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let seq = dims[1];
        let positions = match kind {
            "text" => &self.text_positional,
            _ => &self.audio_positional,
        };
        if start_pos + seq > positions.dim(1)? {
            return Err(Error::InferenceError(format!(
                "position range {}..{} exceeds model limit {}",
                start_pos,
                start_pos + seq,
                positions.dim(1)?
            )));
        }

        let positions = positions.narrow(1, start_pos, seq)?;
        x.broadcast_add(&positions).map_err(Into::into)
    }
}
