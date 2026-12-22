use super::sampling::DecoderSampler;
use super::*;
use std::collections::HashMap;

// Zero attention/FFN and EOS-dominant logits isolate decoder policy from learned behavior.
pub(crate) fn model() -> GPTModel {
    model_on(&Device::Cpu, DType::F32, 6)
}

fn model_on(target: &Device, dtype: DType, dominant_token: usize) -> GPTModel {
    let device = &Device::Cpu;
    let mut weights = HashMap::new();
    for (key, rows, offset) in [
        ("model.ar_text_embedding.word_embeddings.weight", 8, 0.0),
        ("model.ar_audio_embedding.word_embeddings.weight", 7, 8.0),
    ] {
        let values: Vec<f32> = (0..rows * 16)
            .map(|i| {
                if i % 16 == 0 {
                    128.0 + offset
                } else {
                    (i / 16) as f32 / 8.0 + offset
                }
            })
            .collect();
        weights.insert(
            key.to_owned(),
            Tensor::from_vec(values, (rows, 16), device).unwrap(),
        );
    }
    for (key, rows, cols) in [
        ("model.h.layers.0.self_attn.in_proj_weight", 48, 16),
        ("model.h.layers.0.self_attn.out_proj.weight", 16, 16),
        ("model.h.layers.0.linear1.weight", 32, 16),
        ("model.h.layers.0.linear2.weight", 16, 32),
    ] {
        weights.insert(
            key.to_owned(),
            Tensor::zeros((rows, cols), DType::F32, device).unwrap(),
        );
    }
    for (key, len) in [
        ("model.h.layers.0.self_attn.in_proj_bias", 48),
        ("model.h.layers.0.self_attn.out_proj.bias", 16),
        ("model.h.layers.0.linear1.bias", 32),
        ("model.h.layers.0.linear2.bias", 16),
        ("model.h.layers.0.norm1.bias", 16),
        ("model.h.layers.0.norm2.bias", 16),
    ] {
        weights.insert(
            key.to_owned(),
            Tensor::zeros(len, DType::F32, device).unwrap(),
        );
    }
    for key in [
        "model.h.layers.0.norm1.weight",
        "model.h.layers.0.norm2.weight",
    ] {
        weights.insert(
            key.to_owned(),
            Tensor::ones(16, DType::F32, device).unwrap(),
        );
    }
    let mut output = vec![0.0f32; 7 * 16];
    output[dominant_token * 16] = 100.0;
    weights.insert(
        "model.ar_predict_layer.weight".into(),
        Tensor::from_vec(output, (7, 16), device).unwrap(),
    );
    let mut projection = vec![0.0f32; 16 * 1024];
    for i in 0..16 {
        projection[i * 1024 + i] = 1.0;
    }
    weights.insert(
        "model.bert_proj.weight".into(),
        Tensor::from_vec(projection, (16, 1024), device).unwrap(),
    );
    weights.insert(
        "model.bert_proj.bias".into(),
        Tensor::from_vec((0..16).map(|i| i as f32 / 16.0).collect(), 16, device).unwrap(),
    );
    for (key, alpha) in [
        ("model.ar_text_position.alpha", 1.25f32),
        ("model.ar_audio_position.alpha", 0.75),
    ] {
        weights.insert(key.to_owned(), Tensor::new(&[alpha], device).unwrap());
    }
    let file = tempfile::NamedTempFile::new().unwrap();
    candle_core::safetensors::save(&weights, file.path()).unwrap();
    GPTModel::load_with_device(file.path().to_str().unwrap(), target, dtype).unwrap()
}

fn generate(model: &GPTModel, mode: &str, phones: &[usize], max_tokens: usize) -> Vec<usize> {
    let prompt = &[2, 4];
    let bert = Tensor::full(0.125f32, (1, phones.len(), 16), &model.device).unwrap();
    match mode {
        "plain" => model.generate_with_prompts_aligned_bert(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
        ),
        "kv" => model.generate_with_prompts_aligned_bert_kv_cache(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
        ),
        "static" => model.generate_with_static_kv(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
            64,
        ),
        "graph-fallback" => model.generate_with_cuda_graph(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
            64,
        ),
        _ => unreachable!(),
    }
    .unwrap()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a BF16-capable CUDA GPU"]
fn forced_cuda_graph_keeps_non_f32_on_eager_kv() {
    let model = model_on(&Device::new_cuda_with_stream(0).unwrap(), DType::BF16, 1);
    model.set_sampling_seed(Some(42)).unwrap();
    let expected = generate(&model, "static", &[1, 3, 2], 16);
    assert_eq!(expected.len(), 16); // Goes past the first EOS-eligible sample.
    model.set_sampling_seed(Some(42)).unwrap();
    assert_eq!(generate(&model, "graph-fallback", &[1, 3, 2], 16), expected);
}

#[test]
fn conditioned_decoders_preserve_seeded_sampling_eos_and_token_budgets() {
    let model = model();
    for seed in [0, 42] {
        for max_tokens in [1, 8, 11, 16] {
            model.set_sampling_seed(Some(seed)).unwrap();
            let expected = generate(&model, "plain", &[1, 3, 2], max_tokens);
            assert_eq!(expected.len(), max_tokens.min(11));
            assert!(expected.iter().all(|&token| token < 6));
            for mode in ["kv", "static", "graph-fallback"] {
                model.set_sampling_seed(Some(seed)).unwrap();
                assert_eq!(
                    generate(&model, mode, &[1, 3, 2], max_tokens),
                    expected,
                    "{mode}, seed={seed}, max_tokens={max_tokens}"
                );
            }
            if seed == 42 && max_tokens == 16 {
                assert_eq!(expected, vec![0, 3, 1, 3, 5, 3, 5, 2, 5, 0, 3]);
            }
        }
    }
}

#[test]
fn legacy_generator_keeps_its_distinct_eos_behavior() {
    let model = model();
    model.set_sampling_seed(Some(42)).unwrap();
    assert!(
        model
            .generate(&[1, 2], 1, 1.0, 0.8, 1.0, 16)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn hybrid_mask_keeps_text_bidirectional_and_audio_causal() {
    let mask = model()
        .create_hybrid_mask(2, 5)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert_eq!(
        mask,
        vec![
            vec![0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    );
}

#[test]
fn bert_projection_removes_special_tokens_and_preserves_word2ph() {
    let model = model();
    let values: Vec<f32> = [99.0, 10.0, 20.0, 88.0]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 1024))
        .collect();
    let raw = Tensor::from_vec(values, (1, 4, 1024), &Device::Cpu).unwrap();
    for input in [&raw, &raw.transpose(1, 2).unwrap()] {
        for (word2ph, expected) in [
            (vec![1, 2], vec![10.0, 20.0, 20.0]),
            (vec![0, 3], vec![20.0, 20.0, 20.0]),
            (vec![], vec![10.0, 10.0, 20.0]),
        ] {
            let actual = model.project_and_align_bert(input, &word2ph, 3).unwrap();
            let expected: Vec<f32> = expected
                .into_iter()
                .flat_map(|value| (0..16).map(move |i| value + i as f32 / 16.0))
                .collect();
            assert_eq!(actual.dims(), &[1, 3, 16]);
            assert_eq!(
                actual.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected
            );
        }
    }
}

#[test]
fn embedding_vocabularies_and_positional_ranges_remain_distinct() {
    let model = model();
    let ids = Tensor::new(&[1i64, 2], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let text = model.lookup_text_tokens(&ids, 2).unwrap();
    let audio = model.lookup_audio_tokens(&ids, 2).unwrap();
    assert_eq!(text.dims(), &[1, 2, 16]);
    assert_eq!(audio.dims(), &[1, 2, 16]);
    assert_eq!(
        text.flatten_all().unwrap().to_vec1::<f32>().unwrap()[1],
        0.125
    );
    assert_eq!(
        audio.flatten_all().unwrap().to_vec1::<f32>().unwrap()[1],
        8.125
    );
    let zero = Tensor::zeros((1, 1, 16), DType::F32, &Device::Cpu).unwrap();
    let text = model
        .add_sine_positional_pub(&zero, "text")
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let audio = model
        .add_sine_positional_pub(&zero, "audio")
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(text[1], 1.25);
    assert_eq!(audio[1], 0.75);
    assert!(model.lookup_audio_token(7).is_err());
    assert!(model.add_sine_positional_at(&zero, 2048).is_err());
}

#[test]
fn sampling_penalizes_each_history_token_once_and_reports_raw_argmax() {
    let model = model();
    let logits = Tensor::new(&[8.0f32, 3.0, -5.0], &Device::Cpu).unwrap();
    assert_eq!(
        model
            .sample_token(&logits, 1, 1.0, 1.0, 2.0, &[0, 0], &[0])
            .unwrap(),
        (0, 0)
    );
    let logits = Tensor::new(&[-1.0f32, -1.5, -5.0], &Device::Cpu).unwrap();
    assert_eq!(
        model
            .sample_token(&logits, 1, 1.0, 1.0, 2.0, &[0], &[])
            .unwrap(),
        (1, 0)
    );
}

#[test]
fn nucleus_filter_runs_before_temperature_scaling() {
    let model = model();
    model.set_sampling_seed(Some(42)).unwrap();
    let logits = Tensor::new(&[2.0f32, 1.0, 0.0], &Device::Cpu).unwrap();
    for _ in 0..32 {
        assert_eq!(
            model
                .sample_token(&logits, 0, 0.65, 50.0, 1.0, &[], &[])
                .unwrap(),
            (0, 0)
        );
    }
}

#[test]
fn shared_prefill_preserves_separate_embeddings_positions_and_layout() {
    let model = model();
    let phones = [1usize, 3, 2];
    let prompt = [2usize, 4];
    let text_ids = Tensor::new(&[1i64, 3, 2], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let audio_ids = Tensor::new(&[2i64, 4], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    for bert in [0.0f32, 0.125] {
        let condition = Tensor::full(bert, (1, 3, 16), &Device::Cpu).unwrap();
        let text = model
            .embed_phonemes(&phones)
            .unwrap()
            .broadcast_add(&condition)
            .unwrap();
        let actual = model.prepare_prefill(&text, &prompt).unwrap();
        let expected_text = model
            .lookup_text_tokens(&text_ids, 3)
            .unwrap()
            .broadcast_add(&condition)
            .unwrap();
        let expected_text = model
            .add_sine_positional_pub(&expected_text, "text")
            .unwrap();
        let expected_audio = model.lookup_audio_tokens(&audio_ids, 2).unwrap();
        let expected_audio = model
            .add_sine_positional_pub(&expected_audio, "audio")
            .unwrap();
        let expected = Tensor::cat(&[&expected_text, &expected_audio], 1).unwrap();
        assert_eq!(actual.dims(), &[1, 5, 16]);
        assert_eq!(
            actual.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
}

#[test]
fn conditioned_sampler_stops_on_raw_argmax_eos_after_consuming_the_sample() {
    let model = model();
    let logits = Tensor::new(&[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1], &Device::Cpu).unwrap();
    let history = vec![1usize; 11];
    model.set_sampling_seed(Some(42)).unwrap();
    let (sampled, argmax) = model
        .sample_token(&logits, 0, 1.0, 50.0, 1.0, &[2], &history)
        .unwrap();
    assert!(sampled < 6);
    assert_eq!(argmax, 6);
    let next_random = model.sampling_rng.uniform().unwrap();
    model.set_sampling_seed(Some(42)).unwrap();
    let mut sampler = DecoderSampler::new(&model, 0, 1.0, 50.0, 1.0);
    assert_eq!(sampler.sample_next(&logits, &[2], &history).unwrap(), None);
    assert_eq!(model.sampling_rng.uniform().unwrap(), next_random);
    for len in 0..11 {
        assert!(
            sampler
                .sample_next(&logits, &[2], &history[..len])
                .unwrap()
                .is_some()
        );
    }
}

#[test]
fn zero_generation_budget_returns_no_tokens_in_every_conditioned_decoder() {
    let model = model();
    for mode in ["plain", "kv", "static", "graph-fallback"] {
        assert!(generate(&model, mode, &[1, 3, 2], 0).is_empty(), "{mode}");
    }
}

#[test]
fn empty_text_returns_no_tokens_in_every_conditioned_decoder() {
    let model = model();
    for mode in ["plain", "kv", "static", "graph-fallback"] {
        assert!(generate(&model, mode, &[], 16).is_empty(), "{mode}");
    }
}

#[test]
fn dynamic_kv_large_budget_still_stops_at_eos() {
    let model = model();
    model.set_sampling_seed(Some(42)).unwrap();
    let expected = generate(&model, "kv", &[1, 3, 2], 16);
    model.set_sampling_seed(Some(42)).unwrap();
    assert_eq!(generate(&model, "kv", &[1, 3, 2], 4096), expected);
}

#[test]
fn dynamic_kv_rejects_overflowing_generation_budget() {
    let model = model();
    let result = model.generate_with_prompts_aligned_bert_kv_cache(
        &[1, 2],
        &[2],
        None,
        15,
        0.95,
        0.8,
        1.35,
        usize::MAX,
    );
    assert!(matches!(result, Err(Error::ConfigError(_))));
}

#[test]
fn invalid_static_kv_capacity_returns_an_error_instead_of_panicking() {
    let model = model();
    for (max_tokens, capacity) in [(16, 3), (usize::MAX, 64)] {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.generate_with_static_kv(
                &[1, 2],
                &[2],
                None,
                15,
                0.95,
                0.8,
                1.35,
                max_tokens,
                capacity,
            )
        }));
        assert!(
            result.is_ok(),
            "invalid capacity must be reported as Result::Err"
        );
        assert!(matches!(result.unwrap(), Err(Error::ConfigError(_))));
    }
}

fn generate_cancellable(
    model: &GPTModel,
    mode: &str,
    phones: &[usize],
    max_tokens: usize,
    cancel: &crate::CancelToken,
) -> Result<Vec<usize>> {
    let prompt = &[2, 4];
    let bert = Tensor::full(0.125f32, (1, phones.len(), 16), &model.device).unwrap();
    match mode {
        "plain" => model.generate_with_prompts_aligned_bert_cancellable(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
            cancel,
        ),
        "kv" => model.generate_with_prompts_aligned_bert_kv_cache_cancellable(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
            cancel,
        ),
        "static" => model.generate_with_static_kv_cancellable(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
            512,
            cancel,
        ),
        "graph-fallback" => model.generate_with_cuda_graph_cancellable(
            phones,
            prompt,
            Some(&bert),
            0,
            1.0,
            0.8,
            1.0,
            max_tokens,
            512,
            cancel,
        ),
        _ => unreachable!(),
    }
}

#[test]
fn cancellable_decoders_match_uncancelled_and_abort_when_cancelled() {
    let model = model();
    for mode in ["plain", "kv", "static", "graph-fallback"] {
        let active = crate::CancelToken::new();
        model.set_sampling_seed(Some(42)).unwrap();
        let expected = generate(&model, mode, &[1, 3, 2], 16);
        model.set_sampling_seed(Some(42)).unwrap();
        let actual = generate_cancellable(&model, mode, &[1, 3, 2], 16, &active).unwrap();
        assert_eq!(actual, expected, "{mode}");

        let cancelled = crate::CancelToken::new();
        cancelled.cancel();
        let err = generate_cancellable(&model, mode, &[1, 3, 2], 16, &cancelled)
            .expect_err("pre-cancelled decode must return Error::Cancelled");
        assert!(err.is_cancelled(), "{mode}: {err}");
    }

    let active = crate::CancelToken::new();
    model.set_sampling_seed(Some(42)).unwrap();
    let expected = model
        .generate_with_prompts(&[1, 3, 2], &[2, 4], None, &[], 0, 1.0, 0.8, 1.0, 16)
        .unwrap();
    model.set_sampling_seed(Some(42)).unwrap();
    let actual = model
        .generate_with_prompts_cancellable(
            &[1, 3, 2],
            &[2, 4],
            None,
            &[],
            0,
            1.0,
            0.8,
            1.0,
            16,
            &active,
        )
        .unwrap();
    assert_eq!(actual, expected);

    let cancelled = crate::CancelToken::new();
    cancelled.cancel();
    let err = model
        .generate_with_prompts_cancellable(
            &[1, 3, 2],
            &[2, 4],
            None,
            &[],
            0,
            1.0,
            0.8,
            1.0,
            16,
            &cancelled,
        )
        .unwrap_err();
    assert!(err.is_cancelled(), "{err}");
}

#[test]
fn cancellable_decoders_stop_mid_generation_when_signalled_from_another_thread() {
    // Non-EOS dominant token (1 < 6) ensures decoding runs up to max_tokens unless cancelled.
    let model = std::sync::Arc::new(model_on(&Device::Cpu, DType::F32, 1));
    for mode in ["plain", "kv", "static", "graph-fallback"] {
        let cancel = crate::CancelToken::new();
        let trigger = cancel.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            trigger.cancel();
        });
        let err = generate_cancellable(&model, mode, &[1, 3, 2], 400, &cancel)
            .expect_err("mid-decode cancellation must abort before max_tokens");
        stopper.join().unwrap();
        assert!(err.is_cancelled(), "{mode}: {err}");
    }
}

#[test]
fn nontrivial_multi_layer_attention_and_decoders_match_across_plain_kv_and_static() {
    let device = &Device::Cpu;
    let hidden = 32usize; // 16 heads * head_dim 2
    let ffn = 64usize;
    let num_layers = 3usize;
    let mut weights = HashMap::new();

    let det_tensor = |count: usize, shape: &[usize], scale: f32, phase: usize| {
        let vals: Vec<f32> = (0..count)
            .map(|i| (((i * 17 + phase * 31) % 97) as f32 - 48.0) * scale)
            .collect();
        Tensor::from_vec(vals, shape, device).unwrap()
    };

    weights.insert(
        "model.ar_text_embedding.word_embeddings.weight".into(),
        det_tensor(16 * hidden, &[16, hidden], 0.02, 1),
    );
    weights.insert(
        "model.ar_audio_embedding.word_embeddings.weight".into(),
        det_tensor(17 * hidden, &[17, hidden], 0.02, 2),
    );
    for l in 0..num_layers {
        let p = format!("model.h.layers.{l}");
        weights.insert(
            format!("{p}.self_attn.in_proj_weight"),
            det_tensor(3 * hidden * hidden, &[3 * hidden, hidden], 0.015, 10 + l),
        );
        weights.insert(
            format!("{p}.self_attn.in_proj_bias"),
            det_tensor(3 * hidden, &[3 * hidden], 0.005, 20 + l),
        );
        weights.insert(
            format!("{p}.self_attn.out_proj.weight"),
            det_tensor(hidden * hidden, &[hidden, hidden], 0.015, 30 + l),
        );
        weights.insert(
            format!("{p}.self_attn.out_proj.bias"),
            det_tensor(hidden, &[hidden], 0.005, 40 + l),
        );
        weights.insert(
            format!("{p}.linear1.weight"),
            det_tensor(ffn * hidden, &[ffn, hidden], 0.015, 50 + l),
        );
        weights.insert(
            format!("{p}.linear1.bias"),
            det_tensor(ffn, &[ffn], 0.005, 60 + l),
        );
        weights.insert(
            format!("{p}.linear2.weight"),
            det_tensor(hidden * ffn, &[hidden, ffn], 0.015, 70 + l),
        );
        weights.insert(
            format!("{p}.linear2.bias"),
            det_tensor(hidden, &[hidden], 0.005, 80 + l),
        );
        for (ni, norm) in ["norm1", "norm2"].iter().enumerate() {
            let gamma: Vec<f32> = (0..hidden).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
            weights.insert(
                format!("{p}.{norm}.weight"),
                Tensor::from_vec(gamma, hidden, device).unwrap(),
            );
            weights.insert(
                format!("{p}.{norm}.bias"),
                det_tensor(hidden, &[hidden], 0.003, 90 + l * 2 + ni),
            );
        }
    }
    let mut pred = det_tensor(17 * hidden, &[17, hidden], 0.02, 99)
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    // Keep EOS (16) suppressed so all modes run full multi-step attention trajectories.
    for h in 0..hidden {
        pred[16 * hidden + h] = -50.0;
    }
    weights.insert(
        "model.ar_predict_layer.weight".into(),
        Tensor::from_vec(pred, (17, hidden), device).unwrap(),
    );
    weights.insert(
        "model.bert_proj.weight".into(),
        det_tensor(hidden * 1024, &[hidden, 1024], 0.005, 7),
    );
    weights.insert(
        "model.bert_proj.bias".into(),
        det_tensor(hidden, &[hidden], 0.01, 8),
    );

    let model =
        GPTModel::from_state_dict(&crate::utils::StateDict::new(weights), device, DType::F32)
            .unwrap();
    let phones = &[1usize, 4, 7, 2, 9];
    let prompt = &[3usize, 5, 8];
    let bert = det_tensor(phones.len() * hidden, &[1, phones.len(), hidden], 0.01, 11);

    // 1. Direct hidden-state numerical parity across full-sequence plain vs dynamic KV vs static KV.
    let x_emb = model
        .embed_phonemes(phones)
        .unwrap()
        .broadcast_add(&bert)
        .unwrap();
    let prefill = model.prepare_prefill(&x_emb, prompt).unwrap();
    let prefill_len = phones.len() + prompt.len();
    let hybrid_mask = model.create_hybrid_mask(phones.len(), prefill_len).unwrap();

    let mut dyn_kv = crate::utils::KvCacheManager::with_capacity(num_layers, prefill_len + 4);
    let prefill_kv = model
        .transformer
        .forward_from_embedding_kv(&prefill, Some(&hybrid_mask), &mut dyn_kv)
        .unwrap();
    let mut static_kv =
        crate::utils::StaticKvManager::from_dynamic(dyn_kv.clone(), prefill_len + 4).unwrap();

    let mut full_seq = prefill;
    for step in 0..3 {
        let tok_emb = model.lookup_audio_token(2 + step).unwrap();
        let tok_pos = model
            .add_sine_positional_at(&tok_emb, prompt.len() + step)
            .unwrap();
        full_seq = Tensor::cat(&[&full_seq, &tok_pos], 1).unwrap();
        let total_len = full_seq.dim(1).unwrap();
        let full_mask = model.create_hybrid_mask(phones.len(), total_len).unwrap();
        let plain_last = model
            .transformer
            .forward_all_layers_with_mask(&full_seq, &full_mask)
            .unwrap()
            .narrow(1, total_len - 1, 1)
            .unwrap();
        let kv_step = model
            .transformer
            .forward_from_embedding_kv(&tok_pos, None, &mut dyn_kv)
            .unwrap();
        let static_step = model
            .transformer
            .forward_from_embedding_static(&tok_pos, &mut static_kv)
            .unwrap();

        for (label, candidate) in [("kv", &kv_step), ("static", &static_step)] {
            let max_diff = plain_last
                .sub(candidate)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                max_diff < 1e-5,
                "step {step} {label} max hidden diff {max_diff} >= 1e-5"
            );
        }
    }
    let _ = prefill_kv;

    // 2. End-to-end greedy & seeded decode parity across plain, kv, and static_kv.
    let greedy_plain = model
        .generate_with_prompts_aligned_bert(phones, prompt, Some(&bert), 1, 1.0, 1.0, 1.0, 12)
        .unwrap();
    let greedy_kv = model
        .generate_with_prompts_aligned_bert_kv_cache(
            phones,
            prompt,
            Some(&bert),
            1,
            1.0,
            1.0,
            1.0,
            12,
        )
        .unwrap();
    let greedy_static = model
        .generate_with_static_kv(phones, prompt, Some(&bert), 1, 1.0, 1.0, 1.0, 12, 32)
        .unwrap();
    assert_eq!(greedy_plain.len(), 12);
    assert_eq!(greedy_kv, greedy_plain);
    assert_eq!(greedy_static, greedy_plain);
}
