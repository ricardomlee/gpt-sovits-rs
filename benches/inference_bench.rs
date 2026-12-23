//! Benchmark tests for GPT-SoVITS inference

use candle_core::{DType, Device, Tensor};
use criterion::{Criterion, criterion_group, criterion_main};
use gpt_sovits_rs::{AudioBuffer, Language, text_frontend::TextFrontend};
use std::hint::black_box;

fn text_frontend_benchmark(c: &mut Criterion) {
    c.bench_function("text_frontend_init", |b| {
        b.iter(|| black_box(TextFrontend::new().unwrap()))
    });

    let frontend = TextFrontend::new().unwrap();
    for (name, text, language) in [
        (
            "chinese",
            "今天下午三点，我们一起测试语音合成。",
            Language::Chinese,
        ),
        (
            "english",
            "Hello, this is a local speech synthesis benchmark.",
            Language::English,
        ),
        (
            "mixed",
            "这个 API 用 Rust 实现，版本是 1.3.1。",
            Language::Auto,
        ),
    ] {
        c.bench_function(&format!("text_frontend_process/{name}"), |b| {
            b.iter(|| {
                frontend
                    .process_with_word2ph_and_text(black_box(text), language)
                    .unwrap()
            })
        });
    }
}

fn audio_benchmark(c: &mut Criterion) {
    // Audio buffer benchmark
    c.bench_function("audio_buffer_create", |b| {
        b.iter(|| {
            let samples = vec![0.0f32; 24000];
            let _buffer = AudioBuffer::new(black_box(samples), black_box(24000), black_box(1));
        })
    });

    c.bench_function("audio_buffer_normalize", |b| {
        let buffer = AudioBuffer::new(vec![0.5f32; 24000], 24000, 1);
        b.iter(|| {
            let mut buf = buffer.clone();
            buf.normalize();
        })
    });

    c.bench_function("audio_buffer_fade", |b| {
        let buffer = AudioBuffer::new(vec![1.0f32; 24000], 24000, 1);
        b.iter(|| {
            let mut buf = buffer.clone();
            buf.fade_in(100);
            buf.fade_out(100);
        })
    });
}

fn tensor_benchmark(c: &mut Criterion) {
    // Prefer GPU for tensor operations
    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
    eprintln!("Using device: {:?}", device);

    // Tensor operations benchmark
    c.bench_function("tensor_matmul_512x512", |b| {
        let a = Tensor::randn(0.0f32, 0.1f32, (512, 512), &device).unwrap();
        let b_tensor = Tensor::randn(0.0f32, 0.1f32, (512, 512), &device).unwrap();
        b.iter(|| {
            let _ = a.matmul(&b_tensor).unwrap();
        })
    });

    c.bench_function("tensor_softmax", |b| {
        let x = Tensor::randn(0.0f32, 0.1f32, (1, 512), &device).unwrap();
        b.iter(|| {
            let _ = candle_nn::ops::softmax(&x, candle_core::D::Minus1).unwrap();
        })
    });

    c.bench_function("tensor_transpose", |b| {
        let x = Tensor::randn(0.0f32, 0.1f32, (1, 512, 768), &device).unwrap();
        b.iter(|| {
            let _ = x.transpose(1, 2).unwrap();
        })
    });

    c.bench_function("tensor_layer_norm", |b| {
        let x = Tensor::randn(0.0f32, 0.1f32, (1, 50, 512), &device).unwrap();
        let weight = Tensor::ones(512, DType::F32, &device).unwrap();
        let bias = Tensor::zeros(512, DType::F32, &device).unwrap();
        b.iter(|| {
            let _ = candle_nn::ops::layer_norm(&x, &weight, &bias, 1e-5f32).unwrap();
        })
    });
}

fn feature_fusion_benchmark(c: &mut Criterion) {
    // Prefer GPU for feature operations
    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
    eprintln!("Using device: {:?}", device);

    // Simulate BERT feature fusion
    // BERT output: [batch, seq, 768]
    // proj_w: [768, 512] - need to transpose bert to [batch, 768, seq] for matmul
    // Or use [seq, 768] @ [768, 512] = [seq, 512] per sample
    c.bench_function("bert_feature_projection", |b| {
        let bert = Tensor::randn(0.0f32, 0.1f32, (50, 768), &device).unwrap(); // [seq, 768]
        let proj_w = Tensor::randn(0.0f32, 0.01f32, (768, 512), &device).unwrap();
        let proj_b = Tensor::zeros(512, DType::F32, &device).unwrap();
        b.iter(|| {
            let projected = bert.matmul(&proj_w).unwrap(); // [seq, 512]
            let _ = projected
                .broadcast_add(&proj_b.reshape((1, 512)).unwrap())
                .unwrap();
        })
    });

    c.bench_function("hubert_feature_projection", |b| {
        let hubert = Tensor::randn(0.0f32, 0.1f32, (10, 768), &device).unwrap(); // [frames, 768]
        let proj_w = Tensor::randn(0.0f32, 0.01f32, (768, 512), &device).unwrap();
        let proj_b = Tensor::zeros(512, DType::F32, &device).unwrap();
        b.iter(|| {
            let projected = hubert.matmul(&proj_w).unwrap(); // [frames, 512]
            let _ = projected
                .broadcast_add(&proj_b.reshape((1, 512)).unwrap())
                .unwrap();
        })
    });

    c.bench_function("feature_residual_fusion", |b| {
        let emb = Tensor::randn(0.0f32, 0.1f32, (50, 512), &device).unwrap();
        let feat = Tensor::randn(0.0f32, 0.1f32, (50, 512), &device).unwrap();
        let scale = Tensor::full(0.5f32, emb.dims(), &device).unwrap();
        b.iter(|| {
            let scaled_feat = feat.broadcast_mul(&scale).unwrap();
            let _ = emb.broadcast_add(&scaled_feat).unwrap();
        })
    });
}

fn build_benchmark_gpt(
    device: &Device,
    num_layers: usize,
    hidden: usize,
) -> gpt_sovits_rs::models::GPTModel {
    use gpt_sovits_rs::utils::StateDict;
    use std::collections::HashMap;

    let mut weights = HashMap::new();
    let text_vocab = 732usize;
    let audio_vocab = 1025usize; // EOS = 1024 (matches production v2/v2Pro)
    let ffn = hidden * 4; // 2048 for hidden = 512

    weights.insert(
        "model.ar_text_embedding.word_embeddings.weight".into(),
        Tensor::randn(0.0f32, 0.02, (text_vocab, hidden), device).unwrap(),
    );
    weights.insert(
        "model.ar_audio_embedding.word_embeddings.weight".into(),
        Tensor::randn(0.0f32, 0.02, (audio_vocab, hidden), device).unwrap(),
    );

    for i in 0..num_layers {
        let p = format!("model.h.layers.{i}");
        weights.insert(
            format!("{p}.self_attn.in_proj_weight"),
            Tensor::randn(0.0f32, 0.02, (hidden * 3, hidden), device).unwrap(),
        );
        weights.insert(
            format!("{p}.self_attn.in_proj_bias"),
            Tensor::zeros(hidden * 3, DType::F32, device).unwrap(),
        );
        weights.insert(
            format!("{p}.self_attn.out_proj.weight"),
            Tensor::randn(0.0f32, 0.02, (hidden, hidden), device).unwrap(),
        );
        weights.insert(
            format!("{p}.self_attn.out_proj.bias"),
            Tensor::zeros(hidden, DType::F32, device).unwrap(),
        );
        weights.insert(
            format!("{p}.linear1.weight"),
            Tensor::randn(0.0f32, 0.02, (ffn, hidden), device).unwrap(),
        );
        weights.insert(
            format!("{p}.linear1.bias"),
            Tensor::zeros(ffn, DType::F32, device).unwrap(),
        );
        weights.insert(
            format!("{p}.linear2.weight"),
            Tensor::randn(0.0f32, 0.02, (hidden, ffn), device).unwrap(),
        );
        weights.insert(
            format!("{p}.linear2.bias"),
            Tensor::zeros(hidden, DType::F32, device).unwrap(),
        );
        for norm in ["norm1", "norm2"] {
            weights.insert(
                format!("{p}.{norm}.weight"),
                Tensor::ones(hidden, DType::F32, device).unwrap(),
            );
            let mut bias = vec![0.0f32; hidden];
            if norm == "norm2" && i + 1 == num_layers {
                bias[0] = 4.0;
            }
            weights.insert(
                format!("{p}.{norm}.bias"),
                Tensor::from_vec(bias, hidden, device).unwrap(),
            );
        }
    }

    // Make non-EOS token 1 strongly dominant on feature 0 so decoding runs deterministically to max_new_tokens.
    let mut pred = vec![0.0f32; audio_vocab * hidden];
    pred[hidden] = 100.0;
    weights.insert(
        "model.ar_predict_layer.weight".into(),
        Tensor::from_vec(pred, (audio_vocab, hidden), device).unwrap(),
    );
    weights.insert(
        "model.bert_proj.weight".into(),
        Tensor::randn(0.0f32, 0.02, (hidden, 1024), device).unwrap(),
    );
    weights.insert(
        "model.bert_proj.bias".into(),
        Tensor::zeros(hidden, DType::F32, device).unwrap(),
    );
    weights.insert(
        "model.ar_text_position.alpha".into(),
        Tensor::new(&[1.0f32], device).unwrap(),
    );
    weights.insert(
        "model.ar_audio_position.alpha".into(),
        Tensor::new(&[1.0f32], device).unwrap(),
    );

    let sd = StateDict::new(weights);
    gpt_sovits_rs::models::GPTModel::from_state_dict(&sd, device, DType::F32).unwrap()
}

fn insert_wn_conv(
    weights: &mut std::collections::HashMap<String, Tensor>,
    prefix: &str,
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    device: &Device,
) {
    weights.insert(
        format!("{prefix}.weight_g"),
        Tensor::ones((out_ch, 1, 1), DType::F32, device).unwrap(),
    );
    weights.insert(
        format!("{prefix}.weight_v"),
        Tensor::randn(0.0f32, 0.02, (out_ch, in_ch, kernel), device).unwrap(),
    );
    weights.insert(
        format!("{prefix}.bias"),
        Tensor::zeros(out_ch, DType::F32, device).unwrap(),
    );
}

fn insert_plain_conv(
    weights: &mut std::collections::HashMap<String, Tensor>,
    prefix: &str,
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    device: &Device,
) {
    weights.insert(
        format!("{prefix}.weight"),
        Tensor::randn(0.0f32, 0.02, (out_ch, in_ch, kernel), device).unwrap(),
    );
    weights.insert(
        format!("{prefix}.bias"),
        Tensor::zeros(out_ch, DType::F32, device).unwrap(),
    );
}

fn hot_path_benchmark(c: &mut Criterion) {
    use gpt_sovits_rs::models::{
        sovits_decoder::Decoder, sovits_encp::EncP, sovits_flow::ResidualCouplingBlock,
        sovits_ref_enc::RefEnc,
    };
    use gpt_sovits_rs::utils::StateDict;
    use std::collections::HashMap;
    use std::time::Duration;

    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);

    // 1. BERT projection + word2ph phoneme alignment (production 24L x 512H / 2048FFN GPT)
    let gpt = build_benchmark_gpt(&device, 24, 512);
    gpt.set_sampling_seed(Some(42)).unwrap();
    let word2ph: Vec<usize> = (0..48).map(|i| if i % 3 == 0 { 2 } else { 3 }).collect();
    let n_phones = word2ph.iter().sum::<usize>();
    let bert_raw = Tensor::randn(0.0f32, 0.1, (1, 50, 1024), &device).unwrap();

    c.bench_function("bert_align/word2ph_128", |b| {
        b.iter(|| {
            black_box(
                gpt.project_and_align_bert(black_box(&bert_raw), black_box(&word2ph), n_phones)
                    .unwrap(),
            )
        })
    });

    // 2. Production-dimension 24-layer x 512-hidden GPT Prefill (128 tokens) + Decode (32 tokens)
    let phones: Vec<usize> = (0..80).map(|i| (i % 700) + 1).collect();
    let prompt: Vec<usize> = (0..48).map(|i| (i % 1000) + 1).collect();
    let aligned_bert = Tensor::randn(0.0f32, 0.1, (1, phones.len(), 512), &device).unwrap();
    let max_new_tokens = 32usize;

    let mut gpt_group = c.benchmark_group("gpt_decode");
    gpt_group.sample_size(10);
    gpt_group.measurement_time(Duration::from_secs(6));
    gpt_group.bench_function("kv", |b| {
        b.iter(|| {
            let tokens = gpt
                .generate_with_prompts_aligned_bert_kv_cache(
                    black_box(&phones),
                    black_box(&prompt),
                    Some(black_box(&aligned_bert)),
                    0,
                    1.0,
                    0.8,
                    1.0,
                    max_new_tokens,
                )
                .unwrap();
            assert_eq!(tokens.len(), max_new_tokens);
            black_box(tokens)
        })
    });
    gpt_group.bench_function("static_kv", |b| {
        b.iter(|| {
            let tokens = gpt
                .generate_with_static_kv(
                    black_box(&phones),
                    black_box(&prompt),
                    Some(black_box(&aligned_bert)),
                    0,
                    1.0,
                    0.8,
                    1.0,
                    max_new_tokens,
                    256,
                )
                .unwrap();
            assert_eq!(tokens.len(), max_new_tokens);
            black_box(tokens)
        })
    });
    gpt_group.finish();

    // 3. SoVITS hot stages: Flow, EncP, Decoder, RefEnc
    let mut sovits_group = c.benchmark_group("sovits_stages");
    sovits_group.sample_size(20);
    sovits_group.measurement_time(Duration::from_secs(4));

    // 3a. Flow (4 coupling layers x 4 WaveNet layers, channels=192, half=96, hidden=192, cond=512, time=160)
    let mut flow_weights = HashMap::new();
    for idx in [0usize, 2, 4, 6] {
        let p = format!("flow.flows.{idx}");
        insert_plain_conv(&mut flow_weights, &format!("{p}.pre"), 192, 96, 1, &device);
        insert_plain_conv(&mut flow_weights, &format!("{p}.post"), 96, 192, 1, &device);
        insert_wn_conv(
            &mut flow_weights,
            &format!("{p}.enc.cond_layer"),
            2 * 192 * 4,
            512,
            1,
            &device,
        );
        for l in 0..4 {
            insert_wn_conv(
                &mut flow_weights,
                &format!("{p}.enc.in_layers.{l}"),
                384,
                192,
                5,
                &device,
            );
            let res_out = if l < 3 { 384 } else { 192 };
            insert_wn_conv(
                &mut flow_weights,
                &format!("{p}.enc.res_skip_layers.{l}"),
                res_out,
                192,
                1,
                &device,
            );
        }
    }
    let flow = ResidualCouplingBlock::load(
        &StateDict::new(flow_weights),
        "flow.flows",
        &device,
        4,
        DType::F32,
    )
    .unwrap();
    let z_p = Tensor::randn(0.0f32, 0.5, (1, 192, 160), &device).unwrap();
    let y_mask = Tensor::ones((1, 1, 160), DType::F32, &device).unwrap();
    let ge = Tensor::randn(0.0f32, 0.1, (1, 512, 1), &device).unwrap();

    sovits_group.bench_function("flow", |b| {
        b.iter(|| {
            black_box(
                flow.forward(
                    black_box(&z_p),
                    black_box(&y_mask),
                    Some(black_box(&ge)),
                    true,
                )
                .unwrap(),
            )
        })
    });

    // 3b. EncP (3 ssl + 6 text + MRTE + 3 encoder2 layers, hidden=192, ssl_len=100, text_len=60)
    let mut encp_weights = HashMap::new();
    insert_plain_conv(&mut encp_weights, "enc_p.ssl_proj", 192, 768, 1, &device);
    encp_weights.insert(
        "enc_p.text_embedding.weight".into(),
        Tensor::randn(0.0f32, 0.02, (128, 192), &device).unwrap(),
    );
    insert_plain_conv(&mut encp_weights, "enc_p.proj", 384, 192, 1, &device);
    let add_enc_layers = |w: &mut HashMap<String, Tensor>, prefix: &str, count: usize| {
        for i in 0..count {
            for c in ["conv_q", "conv_k", "conv_v", "conv_o"] {
                insert_plain_conv(
                    w,
                    &format!("{prefix}.attn_layers.{i}.{c}"),
                    192,
                    192,
                    1,
                    &device,
                );
            }
            w.insert(
                format!("{prefix}.attn_layers.{i}.emb_rel_k"),
                Tensor::randn(0.0f32, 0.02, (1, 9, 96), &device).unwrap(),
            );
            w.insert(
                format!("{prefix}.attn_layers.{i}.emb_rel_v"),
                Tensor::randn(0.0f32, 0.02, (1, 9, 96), &device).unwrap(),
            );
            insert_plain_conv(
                w,
                &format!("{prefix}.ffn_layers.{i}.conv_1"),
                768,
                192,
                3,
                &device,
            );
            insert_plain_conv(
                w,
                &format!("{prefix}.ffn_layers.{i}.conv_2"),
                192,
                768,
                3,
                &device,
            );
            for norm in ["norm_layers_1", "norm_layers_2"] {
                w.insert(
                    format!("{prefix}.{norm}.{i}.gamma"),
                    Tensor::ones(192, DType::F32, &device).unwrap(),
                );
                w.insert(
                    format!("{prefix}.{norm}.{i}.beta"),
                    Tensor::zeros(192, DType::F32, &device).unwrap(),
                );
            }
        }
    };
    add_enc_layers(&mut encp_weights, "enc_p.encoder_ssl", 3);
    add_enc_layers(&mut encp_weights, "enc_p.encoder_text", 6);
    add_enc_layers(&mut encp_weights, "enc_p.encoder2", 3);
    insert_plain_conv(&mut encp_weights, "enc_p.mrte.c_pre", 512, 192, 1, &device);
    insert_plain_conv(
        &mut encp_weights,
        "enc_p.mrte.text_pre",
        512,
        192,
        1,
        &device,
    );
    insert_plain_conv(&mut encp_weights, "enc_p.mrte.c_post", 192, 512, 1, &device);
    for c in ["conv_q", "conv_k", "conv_v", "conv_o"] {
        insert_plain_conv(
            &mut encp_weights,
            &format!("enc_p.mrte.cross_attention.{c}"),
            512,
            512,
            1,
            &device,
        );
    }
    let encp = EncP::load(
        &StateDict::new(encp_weights),
        &device,
        192,
        6,
        192,
        DType::F32,
    )
    .unwrap();
    let quantized = Tensor::randn(0.0f32, 0.2, (1, 768, 100), &device).unwrap();
    let text_ids = Tensor::from_vec((0..60i64).collect::<Vec<_>>(), (1, 60), &device).unwrap();

    sovits_group.bench_function("encp", |b| {
        b.iter(|| {
            black_box(
                encp.forward(
                    black_box(&quantized),
                    &[100],
                    black_box(&text_ids),
                    &[60],
                    black_box(&ge),
                    1.0,
                )
                .unwrap(),
            )
        })
    });

    // 3c. Decoder (production v2 5 upsample stages [10, 8, 2, 2, 2] = 640x + 15 ResBlock1 blocks)
    sovits_group.sample_size(10);
    let mut dec_weights = HashMap::new();
    insert_plain_conv(&mut dec_weights, "dec.conv_pre", 512, 192, 7, &device);
    insert_plain_conv(&mut dec_weights, "dec.cond", 512, 512, 1, &device);
    let ups = [
        ("dec.ups.0", 512, 256, 20),
        ("dec.ups.1", 256, 128, 16),
        ("dec.ups.2", 128, 64, 4),
        ("dec.ups.3", 64, 32, 4),
        ("dec.ups.4", 32, 16, 4),
    ];
    for (prefix, in_ch, out_ch, kernel) in ups {
        dec_weights.insert(
            format!("{prefix}.weight_g"),
            Tensor::ones((in_ch, 1, 1), DType::F32, &device).unwrap(),
        );
        dec_weights.insert(
            format!("{prefix}.weight_v"),
            Tensor::randn(0.0f32, 0.02, (in_ch, out_ch, kernel), &device).unwrap(),
        );
        dec_weights.insert(
            format!("{prefix}.bias"),
            Tensor::zeros(out_ch, DType::F32, &device).unwrap(),
        );
    }
    let stage_channels = [256usize, 128, 64, 32, 16];
    let kernels = [3usize, 7, 11];
    for (stage, &ch) in stage_channels.iter().enumerate() {
        for (k_idx, &ks) in kernels.iter().enumerate() {
            let rb = stage * 3 + k_idx;
            for ci in 0..3 {
                insert_wn_conv(
                    &mut dec_weights,
                    &format!("dec.resblocks.{rb}.convs1.{ci}"),
                    ch,
                    ch,
                    ks,
                    &device,
                );
                insert_wn_conv(
                    &mut dec_weights,
                    &format!("dec.resblocks.{rb}.convs2.{ci}"),
                    ch,
                    ch,
                    ks,
                    &device,
                );
            }
        }
    }
    insert_plain_conv(&mut dec_weights, "dec.conv_post", 1, 16, 7, &device);
    let decoder = Decoder::load(&StateDict::new(dec_weights), &device, DType::F32).unwrap();
    let dec_in = Tensor::randn(0.0f32, 0.2, (1, 192, 40), &device).unwrap();

    sovits_group.bench_function("decoder", |b| {
        b.iter(|| {
            black_box(
                decoder
                    .forward(black_box(&dec_in), Some(black_box(&ge)))
                    .unwrap(),
            )
        })
    });

    // 3d. RefEnc (MelStyleEncoder on [1, 704, 200])
    let mut ref_weights = HashMap::new();
    let insert_linear =
        |w: &mut HashMap<String, Tensor>, prefix: &str, out_f: usize, in_f: usize| {
            w.insert(
                format!("{prefix}.weight"),
                Tensor::randn(0.0f32, 0.02, (out_f, in_f), &device).unwrap(),
            );
            w.insert(
                format!("{prefix}.bias"),
                Tensor::zeros(out_f, DType::F32, &device).unwrap(),
            );
        };
    insert_linear(&mut ref_weights, "ref_enc.spectral.0.fc", 128, 704);
    insert_linear(&mut ref_weights, "ref_enc.spectral.3.fc", 128, 128);
    insert_plain_conv(
        &mut ref_weights,
        "ref_enc.temporal.0.conv1.conv",
        256,
        128,
        5,
        &device,
    );
    insert_plain_conv(
        &mut ref_weights,
        "ref_enc.temporal.1.conv1.conv",
        256,
        128,
        5,
        &device,
    );
    for proj in ["w_qs", "w_ks", "w_vs", "fc"] {
        insert_linear(
            &mut ref_weights,
            &format!("ref_enc.slf_attn.{proj}"),
            128,
            128,
        );
    }
    insert_linear(&mut ref_weights, "ref_enc.fc.fc", 512, 128);
    let ref_enc = RefEnc::load(&StateDict::new(ref_weights), &device, DType::F32).unwrap();
    let ref_spec = Tensor::randn(0.0f32, 0.5, (1, 704, 200), &device).unwrap();
    let ref_mask = Tensor::ones((1, 1, 200), DType::F32, &device).unwrap();

    sovits_group.bench_function("ref_enc", |b| {
        b.iter(|| {
            black_box(
                ref_enc
                    .forward(black_box(&ref_spec), black_box(&ref_mask))
                    .unwrap(),
            )
        })
    });

    sovits_group.finish();
}

fn criterion_benchmark(c: &mut Criterion) {
    text_frontend_benchmark(c);
    audio_benchmark(c);
    tensor_benchmark(c);
    feature_fusion_benchmark(c);
    hot_path_benchmark(c);
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
