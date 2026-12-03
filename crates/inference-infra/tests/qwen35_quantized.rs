//! Explicit real-artifact numerical gate, not an agent/profile qualification.
#[path = "support/numerical_capture.rs"]
mod numerical_capture;
#[path = "support/qwen35.rs"]
mod qwen35;
use inference_infra::decoder::qwen35::{
    model::{ForwardOptions, MlxQwen35Model},
    weights::AttentionWeights,
};
use mlx_ffi::{Device, DeviceType, Stream};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[test]
#[ignore = "requires ALLOY_ORNITH_ARTIFACT and ALLOY_ORNITH_REFERENCE with pinned offline capture"]
fn ornith_9b_quantized_native_reference() {
    check_quantized_reference(
        "ALLOY_ORNITH_ARTIFACT",
        "ALLOY_ORNITH_REFERENCE",
        include_str!("fixtures/ornith_1_5_9b_profile.json"),
        (4096, 32, 32, false),
    );
}

#[test]
#[ignore = "requires ALLOY_QWEN35_SMALL_ARTIFACT and ALLOY_QWEN35_SMALL_REFERENCE with pinned offline capture"]
fn qwen35_0_8b_quantized_native_reference() {
    check_quantized_reference(
        "ALLOY_QWEN35_SMALL_ARTIFACT",
        "ALLOY_QWEN35_SMALL_REFERENCE",
        include_str!("fixtures/qwen35_0_8b_profile.json"),
        (1024, 24, 16, true),
    );
}

#[test]
#[ignore = "requires ALLOY_QWEN35_9B_ARTIFACT with the pinned full MLX checkpoint"]
fn qwen35_9b_full_checkpoint_text_smoke() {
    let profile: Value =
        serde_json::from_str(include_str!("fixtures/qwen35_9b_profile.json")).unwrap();
    let (config, weights) = qwen35::load(&profile, "ALLOY_QWEN35_9B_ARTIFACT");
    assert_eq!((config.hidden, config.linear_layers.len()), (4096, 32));
    let stream = Stream::new(&Device::new(DeviceType::Gpu, 0).unwrap()).unwrap();
    let model = MlxQwen35Model::from_weights(config, weights, 8 << 30, &stream).unwrap();
    let tokens = [46270, 220, 17, 478, 220, 17, 13, 21134, 25899, 13];
    let mut cache = model.new_cache(16, 1 << 30, &stream).unwrap();
    let logits = model
        .forward(
            &tokens,
            &mut cache,
            ForwardOptions {
                all_logits: false,
                output_limit: 16 << 20,
                work_limit: 1 << 30,
            },
            &stream,
            &|| false,
        )
        .unwrap()
        .into_values();
    assert_eq!(logits.len(), model.config().vocabulary);
    assert!(logits.iter().all(|value| value.is_finite()));
    assert_eq!(cache.len(), tokens.len());
}

#[test]
#[ignore = "requires ALLOY_QWEN38_27B_ARTIFACT with the pinned full MLX checkpoint"]
fn qwen38_27b_full_checkpoint_text_smoke() {
    let profile: Value =
        serde_json::from_str(include_str!("fixtures/qwen38_27b_profile.json")).unwrap();
    let (config, weights) =
        qwen35::load_with_limit(&profile, "ALLOY_QWEN38_27B_ARTIFACT", 24 << 30);
    assert_eq!((config.hidden, config.linear_layers.len()), (5120, 64));
    let stream = Stream::new(&Device::new(DeviceType::Gpu, 0).unwrap()).unwrap();
    let model = MlxQwen35Model::from_weights(config, weights, 24 << 30, &stream).unwrap();
    let tokens = [46270, 220, 17, 478, 220, 17, 13, 21134, 25899, 13];
    let mut cache = model.new_cache(16, 2 << 30, &stream).unwrap();
    let logits = model
        .forward(
            &tokens,
            &mut cache,
            ForwardOptions {
                all_logits: false,
                output_limit: 16 << 20,
                work_limit: 2 << 30,
            },
            &stream,
            &|| false,
        )
        .unwrap()
        .into_values();
    assert_eq!(logits.len(), model.config().vocabulary);
    assert!(logits.iter().all(|value| value.is_finite()));
    assert_eq!(cache.len(), tokens.len());
}

fn check_quantized_reference(
    artifact_env: &str,
    reference_env: &str,
    profile_json: &str,
    (hidden, layers, value_heads, tied): (usize, usize, usize, bool),
) {
    let reference_path = PathBuf::from(std::env::var_os(reference_env).expect("reference"));
    assert!(std::fs::metadata(&reference_path).unwrap().len() < 64 * 1024 * 1024);
    let bytes = std::fs::read(reference_path).unwrap();
    let profile: Value = serde_json::from_str(profile_json).unwrap();
    let label = profile["id"].as_str().unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        profile["reference"]["sha256"]
            .as_str()
            .expect("reference must be frozen before native execution")
    );
    let reference: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(reference["profile"], profile["id"]);
    assert_eq!(
        reference["artifact_revision"],
        profile["artifact"]["revision"]
    );
    assert_eq!(reference["compile_enabled"], false);
    assert_eq!(reference["device"], "gpu");
    assert_eq!(reference["versions"], profile["reference"]["versions"]);
    let (c, w) = qwen35::load(&profile, artifact_env);
    assert_eq!(
        (c.hidden, c.vocabulary, c.linear_layers.len()),
        (hidden, 248320, layers)
    );
    assert_eq!(
        (
            c.head_dim,
            c.rotary_dim,
            c.linear.key_heads,
            c.linear.value_heads
        ),
        (256, 64, 16, value_heads)
    );
    assert_eq!((c.quantization_bits, c.group_size), (4, Some(64)));
    assert_eq!(w.embedding.bits(), Some(4));
    assert_eq!(c.tied_embeddings, tied);
    assert_eq!(w.head.is_none(), tied);
    if let Some(head) = &w.head {
        assert_eq!(head.bits(), Some(4));
    }
    for (i, layer) in w.layers.iter().enumerate() {
        for matrix in [&layer.gate, &layer.up, &layer.down] {
            assert_eq!(matrix.bits(), Some(4));
        }
        match &layer.attention {
            AttentionWeights::Linear(a) => {
                assert!((i + 1) % 4 != 0);
                for matrix in [&a.qkv, &a.z, &a.a, &a.b, &a.output] {
                    assert_eq!(matrix.bits(), Some(4));
                }
            }
            AttentionWeights::Full(a) => {
                assert_eq!((i + 1) % 4, 0);
                for matrix in [&a.q, &a.k, &a.v, &a.output] {
                    assert_eq!(matrix.bits(), Some(4));
                }
            }
        }
    }
    let stream = Stream::new(&Device::new(DeviceType::Gpu, 0).unwrap()).unwrap();
    let weight_plan = c.weight_payload_plan().unwrap();
    let model = MlxQwen35Model::from_weights(c, w, 8 * 1024 * 1024 * 1024, &stream).unwrap();
    assert_eq!(weight_plan.payload_bytes, model.weight_payload_bytes());
    assert!(weight_plan.largest_upload_bytes < weight_plan.payload_bytes);
    eprintln!(
        "{label} resident payload={} measured_buffers={}",
        model.weight_payload_bytes(),
        model.weight_buffer_bytes().unwrap()
    );
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    let options = ForwardOptions {
        // The frozen eager reference projects every prompt position, then
        // selects the final row. Match that matrix geometry for strict FR8.
        all_logits: true,
        output_limit: 16 * 1024 * 1024,
        work_limit: 1024 * 1024 * 1024,
    };
    let mut maximum_absolute = 0f64;
    let mut maximum_relative = 0f64;
    for (case_index, case) in cases.iter().enumerate() {
        assert_eq!(case["tokens"], profile["prompt_tokens"][case_index]);
        assert_eq!(case["decode_tokens"], serde_json::json!([19, 13]));
        let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let mut cache = model
            .new_cache(tokens.len() + 2, 1024 * 1024 * 1024, &stream)
            .unwrap();
        let mut actual = vec![
            model
                .forward(&tokens, &mut cache, options, &stream, &|| false)
                .unwrap()
                .into_values(),
        ];
        let decode_tokens = [19, 13];
        for token in decode_tokens {
            actual.push(
                model
                    .forward(&[token], &mut cache, options, &stream, &|| false)
                    .unwrap()
                    .into_values(),
            );
        }
        assert_eq!(cache.len(), tokens.len() + 2);
        let mut last_cache = model
            .new_cache(tokens.len() + 2, 1024 * 1024 * 1024, &stream)
            .unwrap();
        for (row, chunk) in [tokens.as_slice(), &[19], &[13]].into_iter().enumerate() {
            let last = model
                .forward(
                    chunk,
                    &mut last_cache,
                    ForwardOptions {
                        all_logits: false,
                        ..options
                    },
                    &stream,
                    &|| false,
                )
                .unwrap()
                .into_values();
            let full = &actual[row][actual[row].len() - 248320..];
            assert_eq!(last.len(), full.len());
            for (&a, &b) in last.iter().zip(full) {
                assert!(a.is_finite() && (a - b).abs() <= 0.02 + 0.01 * b.abs());
            }
            // Selecting logits must not change recurrent or KV continuation.
            if row > 0 {
                assert_eq!(last, full);
            }
        }
        assert_eq!(last_cache.len(), cache.len());
        let expected = case["logits"].as_array().unwrap();
        assert_eq!(expected.len(), 3);
        for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let actual = &actual[actual.len() - 248320..];
            numerical_capture::record(
                &profile,
                case_index,
                row,
                &tokens,
                &decode_tokens[..row],
                actual,
            );
            let expected: Vec<f64> = serde_json::from_value(expected.clone()).unwrap();
            assert_eq!(actual.len(), 248320);
            assert_eq!(actual.len(), expected.len());
            let mut abs = 0f64;
            let mut rel = 0f64;
            let mut worst = (0, 0f64, 0f64);
            for (index, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert!(a.is_finite() && e.is_finite());
                let difference = (f64::from(a) - e).abs();
                abs = abs.max(difference);
                let ratio = if difference == 0.0 {
                    0.0
                } else {
                    difference / e.abs()
                };
                if ratio > rel {
                    rel = ratio;
                    worst = (index, f64::from(a), e);
                }
            }
            eprintln!(
                "{label} case={case_index} row={row} max_abs={abs} max_pointwise_relative={rel} worst={worst:?}"
            );
            maximum_absolute = maximum_absolute.max(abs);
            maximum_relative = maximum_relative.max(rel);
        }
    }
    assert!(
        maximum_absolute < 0.02 && maximum_relative < 0.01,
        "strict {label} FR8 failed: max_abs={maximum_absolute}, max_relative={maximum_relative}"
    );
}
