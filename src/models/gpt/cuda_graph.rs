//! CUDA capture/replay lifecycle and guarded KV fallback.

use super::GPTModel;
use crate::Result;
use candle_core::Tensor;

#[cfg(feature = "cuda")]
mod workspace;
#[cfg(feature = "cuda")]
pub(super) use workspace::{AudioTables, GraphCache};

#[cfg(feature = "cuda")]
use self::workspace::{DecodeWorkspace, bucket_capacity};
#[cfg(feature = "cuda")]
use super::conditioning::check_kv_capacity;
#[cfg(feature = "cuda")]
use super::sampling::{DecoderSampler, MIN_TOKENS_BEFORE_EOS};
#[cfg(feature = "cuda")]
use crate::utils::{KvCacheManager, StaticKvManager};
#[cfg(feature = "cuda")]
use candle_core::{DType, Device};

impl GPTModel {
    /// Decode with one cached CUDA Graph workspace per model. Retains the eager
    /// prefix through the first EOS-eligible sample and validates each capture
    /// against eager static KV before using it. Uses eager KV when capture is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_cuda_graph(
        &self,
        phoneme_ids: &[usize],
        prompt_tokens: &[usize],
        pre_aligned_bert: Option<&Tensor>,
        top_k: usize,
        top_p: f32,
        temperature: f32,
        repetition_penalty: f32,
        max_new_tokens: usize,
        max_kv_len: usize,
    ) -> Result<Vec<usize>> {
        if phoneme_ids.is_empty() || max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cuda")]
        if let Device::Cuda(device) = &self.device {
            let text_len = phoneme_ids.len();
            let prompt_len = prompt_tokens.len();
            let prefill_len = text_len + prompt_len;
            check_kv_capacity(prefill_len, max_new_tokens, max_kv_len)?;
            let stream = device.cuda_stream();
            let generate_eager = || {
                self.generate_with_static_kv(
                    phoneme_ids,
                    prompt_tokens,
                    pre_aligned_bert,
                    top_k,
                    top_p,
                    temperature,
                    repetition_penalty,
                    max_new_tokens,
                    max_kv_len,
                )
            };
            let Some(capacity) = bucket_capacity(max_kv_len, self.transformer.config.max_seq_len)
            else {
                return generate_eager();
            };
            let Some(audio) = &self.graph_audio else {
                return generate_eager();
            };
            if stream.context().is_managing_stream_synchronization() {
                return generate_eager();
            }
            let mut cache = self.graph_cache.lock().map_err(|_| {
                crate::Error::InferenceError("CUDA Graph workspace lock was poisoned".into())
            })?;
            if cache.disabled {
                return generate_eager();
            }
            // One capacity is retained per model. Evict before allocating a different bucket.
            let previous = cache
                .workspace
                .take()
                .filter(|workspace| workspace.kv.max_len == capacity);

            let text = self.embed_phonemes(phoneme_ids)?;
            let text = if let Some(bert) = pre_aligned_bert {
                (text.to_dtype(DType::F32)? + bert.to_dtype(DType::F32)?)?
            } else {
                text
            };
            let input = self.prepare_prefill(&text, prompt_tokens)?;
            let mask = self.create_hybrid_mask(text_len, prefill_len)?;
            let mut dynamic = KvCacheManager::new(self.num_layers);
            let prefill =
                self.transformer
                    .forward_from_embedding_kv(&input, Some(&mask), &mut dynamic)?;
            let last_hidden = prefill.narrow(1, prefill_len - 1, 1)?.squeeze(0)?;
            let first_logits = last_hidden.matmul(&self.ar_predict_layer_t)?.squeeze(0)?;

            let mut sampler =
                DecoderSampler::new(self, top_k, top_p, temperature, repetition_penalty);
            let Some(first) = sampler.sample_next(&first_logits, prompt_tokens, &[])? else {
                cache.workspace = previous;
                return Ok(Vec::new());
            };
            let mut generated = vec![first];
            let mut workspace = if let Some(mut workspace) = previous {
                workspace.reset_kv(dynamic)?;
                workspace
            } else {
                DecodeWorkspace::new(stream, dynamic, capacity)?
            };

            // Keep the established sampling boundary for short utterances and
            // for the first launch's comparison to eager static KV.
            for _ in 0..MIN_TOKENS_BEFORE_EOS {
                if generated.len() >= max_new_tokens {
                    break;
                }
                let logits = self.eager_graph_step(prompt_len, &generated, &mut workspace.kv)?;
                let Some(next) = sampler.sample_next(&logits, prompt_tokens, &generated)? else {
                    cache.workspace = workspace.has_graph().then_some(workspace);
                    return Ok(generated);
                };
                generated.push(next);
            }
            if generated.len() == max_new_tokens {
                cache.workspace = workspace.has_graph().then_some(workspace);
                return Ok(generated);
            }

            let mut reference = if workspace.has_graph() {
                tracing::debug!(capacity, "[GPT cuda-graph] reusing captured workspace");
                None
            } else {
                let mut fork = workspace.kv.fork_valid()?;
                let expected = self.eager_graph_step(prompt_len, &generated, &mut fork)?;
                Some((fork, expected))
            };
            let prepare = if reference.is_some() {
                workspace
                    .capture(self)
                    .and_then(|()| workspace.reset_mask())
            } else {
                workspace.reset_mask()
            };
            let mut preparation_error = prepare.err();
            let mut validate_first = reference.is_some();

            for _ in generated.len()..max_new_tokens {
                let previous_token = generated[generated.len() - 1];
                let audio_pos = prompt_len + generated.len() - 1;
                let replay = match preparation_error.take() {
                    Some(error) => Err(error),
                    None => workspace.replay(audio, previous_token, audio_pos),
                };

                if validate_first && let Some((fork, expected)) = reference.as_mut() {
                    validate_first = false;
                    let validation = match &replay {
                        Ok(actual) => compare_capture_logits(expected, actual),
                        Err(error) => Err(error.to_string()),
                    };
                    if let Err(error) = validation {
                        tracing::warn!(capacity, %error, "[GPT cuda-graph] capture rejected; continuing with eager KV");
                        cache.disabled = true;
                        if let Some(next) =
                            sampler.sample_next(expected, prompt_tokens, &generated)?
                        {
                            generated.push(next);
                            while generated.len() < max_new_tokens {
                                let logits = self.eager_graph_step(prompt_len, &generated, fork)?;
                                let Some(next) =
                                    sampler.sample_next(&logits, prompt_tokens, &generated)?
                                else {
                                    break;
                                };
                                generated.push(next);
                            }
                        }
                        return Ok(generated);
                    }
                    tracing::info!(capacity, "[GPT cuda-graph] Graph captured and validated");
                }

                let logits = replay.inspect_err(|_| cache.disabled = true)?;
                let next = sampler.sample_next(logits, prompt_tokens, &generated)?;
                let Some(next) = next else { break };
                generated.push(next);
            }
            cache.workspace = Some(workspace);
            tracing::info!(
                "[GPT cuda-graph] Generated {} tokens total",
                generated.len()
            );
            return Ok(generated);
        }

        let _ = max_kv_len;
        self.generate_with_prompts_aligned_bert_kv_cache(
            phoneme_ids,
            prompt_tokens,
            pre_aligned_bert,
            top_k,
            top_p,
            temperature,
            repetition_penalty,
            max_new_tokens,
        )
    }

    #[cfg(feature = "cuda")]
    fn eager_graph_step(
        &self,
        prompt_len: usize,
        generated: &[usize],
        kv: &mut StaticKvManager,
    ) -> Result<Tensor> {
        let previous = generated[generated.len() - 1];
        let embedding = self.lookup_audio_token(previous)?;
        let position = prompt_len + generated.len() - 1;
        let input = self.add_sine_positional_at(&embedding, position)?;
        let hidden = self.transformer.forward_from_embedding_static(&input, kv)?;
        Ok(hidden
            .squeeze(0)?
            .matmul(&self.ar_predict_layer_t)?
            .squeeze(0)?)
    }
}

#[cfg(feature = "cuda")]
fn compare_capture_logits(expected: &Tensor, actual: &Tensor) -> std::result::Result<(), String> {
    let read = |tensor: &Tensor| tensor.to_vec1::<f32>().map_err(|error| error.to_string());
    let expected = read(expected)?;
    let actual = read(actual)?;
    if expected.len() != actual.len()
        || expected
            .iter()
            .chain(&actual)
            .any(|value| !value.is_finite())
    {
        return Err("non-finite logits or mismatched logit dimensions".into());
    }
    let max_error = expected
        .iter()
        .zip(&actual)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    if max_error > 1e-3 {
        return Err(format!(
            "first launch logits diverged (max_error={max_error:.6e})"
        ));
    }
    Ok(())
}
