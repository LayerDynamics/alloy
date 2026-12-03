use inference_infra::decoder::gemma4_unified::Gemma4UnifiedConfig;
use serde_json::Value;
use std::collections::BTreeSet;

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
fn unified_architecture_changes_fail_closed() {
    let mut config: Value =
        serde_json::from_str(include_str!("fixtures/gemma4_12b_unified_config.json")).unwrap();
    config["text_config"]["attention_k_eq_v"] = false.into();
    assert!(Gemma4UnifiedConfig::from_json(&config).is_err());
    config["text_config"]["attention_k_eq_v"] = true.into();
    config["quantization"]["language_model.model.layers.0.mlp.gate_proj"]["bits"] = 4.into();
    assert!(Gemma4UnifiedConfig::from_json(&config).is_err());
}
