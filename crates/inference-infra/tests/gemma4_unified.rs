use inference_infra::decoder::{
    gemma4_unified::{Gemma4UnifiedConfig, load_verified_text},
    loader::{CheckpointTensor, CheckpointVerification, LoadOptions},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[test]
fn pinned_12b_unified_geometry_and_complete_index() {
    // Source: mlx-community/gemma-4-12B-4bit at
    // 7d7c99c4d1b1d2ec2b52e2c46821cef2fa22ce0c.
    let config: Value =
        serde_json::from_str(include_str!("fixtures/gemma4_12b_unified_config.json")).unwrap();
    let index: Value =
        serde_json::from_str(include_str!("fixtures/gemma4_12b_unified_index.json")).unwrap();
    let parsed = Gemma4UnifiedConfig::from_json(&config).unwrap();
    let actual: BTreeSet<_> = index["weight_map"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(actual, parsed.expected_tensor_names());
    assert_eq!((parsed.layers.len(), parsed.image_soft_tokens), (48, 280));
}

#[test]
fn pinned_12b_metadata_matches_frozen_manifest() {
    let profile: Value =
        serde_json::from_str(include_str!("fixtures/gemma4_12b_unified_profile.json")).unwrap();
    assert_eq!(
        profile["artifact"]["revision"],
        "7d7c99c4d1b1d2ec2b52e2c46821cef2fa22ce0c"
    );
    assert_eq!(profile["qualification_status"], "unqualified");
    for (name, bytes) in [
        (
            "config.json",
            include_bytes!("fixtures/gemma4_12b_unified_config.json").as_slice(),
        ),
        (
            "model.safetensors.index.json",
            include_bytes!("fixtures/gemma4_12b_unified_index.json").as_slice(),
        ),
    ] {
        let entry = profile["artifact"]["files"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["path"] == name)
            .unwrap();
        assert_eq!(entry["bytes"], bytes.len());
        assert_eq!(entry["sha256"], format!("{:x}", Sha256::digest(bytes)));
    }
}

#[test]
fn unified_architecture_changes_fail_closed() {
    let mut config: Value =
        serde_json::from_str(include_str!("fixtures/gemma4_12b_unified_config.json")).unwrap();
    config["text_config"]["attention_k_eq_v"] = false.into();
    assert!(Gemma4UnifiedConfig::from_json(&config).is_err());
    config["text_config"]["attention_k_eq_v"] = true.into();
    config["quantization"]["language_model.model.layers.0.mlp.gate_proj"]["bits"] = 4.into();
    assert!(Gemma4UnifiedConfig::from_json(&config).is_err());
}

#[test]
#[ignore = "requires ALLOY_GEMMA4_12B_ARTIFACT with the pinned full unified checkpoint"]
fn pinned_12b_real_packed_text_weights_load() {
    let root = PathBuf::from(std::env::var_os("ALLOY_GEMMA4_12B_ARTIFACT").unwrap())
        .canonicalize()
        .unwrap();
    let profile: Value =
        serde_json::from_str(include_str!("fixtures/gemma4_12b_unified_profile.json")).unwrap();
    let pins: BTreeMap<_, _> = profile["artifact"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| {
            let hex = file["sha256"].as_str().unwrap();
            let mut hash = [0; 32];
            for (i, byte) in hash.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
            }
            (root.join(file["path"].as_str().unwrap()), hash)
        })
        .collect();
    let (config, weights) = load_verified_text(
        &root,
        LoadOptions {
            max_file_bytes: 16 << 30,
            max_weight_bytes: 16 << 30,
        },
        &CheckpointVerification {
            sha256: &pins,
            cancelled: &|| false,
        },
    )
    .unwrap();
    assert_eq!(config.layers.len(), 48);
    assert_eq!(weights.len(), 666);
    let CheckpointTensor::Matrix(embedding) = &weights["language_model.model.embed_tokens.weight"]
    else {
        panic!("expected packed text embedding");
    };
    assert_eq!(embedding.bits(), Some(4));
    let CheckpointTensor::Matrix(mlp) =
        &weights["language_model.model.layers.0.mlp.gate_proj.weight"]
    else {
        panic!("expected packed 8-bit MLP");
    };
    assert_eq!(mlp.bits(), Some(8));
}
