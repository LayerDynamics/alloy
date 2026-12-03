//! Geometry and exact tensor inventory for the pinned dense Gemma 4 unified
//! checkpoint. Execution is deliberately registered only after its text,
//! image, and audio paths have native qualification evidence.

use super::loader::{
    CheckpointVerification, LoadOptions, LoadedTensorSet, PackedGeometry, TensorLayout,
    TensorRequest, load_tensor_set_with_packing,
};
use super::model::ModelError;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    Sliding,
    Full,
}

#[derive(Debug, Clone)]
pub struct Gemma4UnifiedConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub vocabulary: usize,
    pub query_heads: usize,
    pub sliding_kv_heads: usize,
    pub global_kv_heads: usize,
    pub sliding_head_dim: usize,
    pub global_head_dim: usize,
    pub context: usize,
    pub window: usize,
    pub image_token_id: u32,
    pub audio_token_id: u32,
    pub image_soft_tokens: usize,
    pub audio_width: usize,
    pub layers: Vec<AttentionKind>,
}

fn invalid(message: impl ToString) -> ModelError {
    ModelError::CheckpointValidation(format!("Gemma 4 unified: {}", message.to_string()))
}

fn positive(value: &Value, key: &str) -> Result<usize, ModelError> {
    value[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| invalid(format!("invalid {key}")))
}

fn token(value: &Value, key: &str) -> Result<u32, ModelError> {
    value[key]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| invalid(format!("invalid {key}")))
}

impl Gemma4UnifiedConfig {
    /// Validate the pinned 12B architecture and its mixed affine4/affine8
    /// recipe before allocating model buffers. Other variants need their own
    /// equation and checkpoint review.
    pub fn from_json(root: &Value) -> Result<Self, ModelError> {
        let text = &root["text_config"];
        let vision = &root["vision_config"];
        let audio = &root["audio_config"];
        if root["model_type"] != "gemma4_unified"
            || root["architectures"] != serde_json::json!(["Gemma4UnifiedForConditionalGeneration"])
            || text["model_type"] != "gemma4_unified_text"
            || vision["model_type"] != "gemma4_unified_vision"
            || audio["model_type"] != "gemma4_unified_audio"
            || root["tie_word_embeddings"] != true
            || text["tie_word_embeddings"] != true
            || text["attention_k_eq_v"] != true
            || text["attention_bias"] != false
            || text["enable_moe_block"] != false
            || text["use_double_wide_mlp"] != false
            || text["hidden_activation"] != "gelu_pytorch_tanh"
            || text["num_kv_shared_layers"] != 0
            || text["hidden_size_per_layer_input"] != 0
        {
            return Err(invalid("unsupported architecture"));
        }
        let count = positive(text, "num_hidden_layers")?;
        let layer_types = text["layer_types"]
            .as_array()
            .filter(|types| types.len() == count)
            .ok_or_else(|| invalid("layer_types length"))?;
        let layers = layer_types
            .iter()
            .map(|kind| match kind.as_str() {
                Some("sliding_attention") => Ok(AttentionKind::Sliding),
                Some("full_attention") => Ok(AttentionKind::Full),
                _ => Err(invalid("unsupported layer type")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let config = Self {
            hidden: positive(text, "hidden_size")?,
            intermediate: positive(text, "intermediate_size")?,
            vocabulary: positive(text, "vocab_size")?,
            query_heads: positive(text, "num_attention_heads")?,
            sliding_kv_heads: positive(text, "num_key_value_heads")?,
            global_kv_heads: positive(text, "num_global_key_value_heads")?,
            sliding_head_dim: positive(text, "head_dim")?,
            global_head_dim: positive(text, "global_head_dim")?,
            context: positive(text, "max_position_embeddings")?,
            window: positive(text, "sliding_window")?,
            image_token_id: token(root, "image_token_id")?,
            audio_token_id: token(root, "audio_token_id")?,
            image_soft_tokens: positive(vision, "num_soft_tokens")?,
            audio_width: positive(audio, "audio_embed_dim")?,
            layers,
        };
        if count != 48
            || config.hidden != 3840
            || config.intermediate != 15360
            || config.vocabulary != 262144
            || config.query_heads != 16
            || config.sliding_kv_heads != 8
            || config.global_kv_heads != 1
            || config.sliding_head_dim != 256
            || config.global_head_dim != 512
            || config.window != 1024
            || config.context != 131072
            || config.image_soft_tokens != 280
            || config.audio_width != 640
            || positive(vision, "mm_embed_dim")? != config.hidden
            || positive(vision, "output_proj_dims")? != config.hidden
            || positive(audio, "output_proj_dims")? != config.audio_width
            || !config.query_heads.is_multiple_of(config.sliding_kv_heads)
        {
            return Err(invalid("unsupported 12B geometry"));
        }
        for (i, kind) in config.layers.iter().enumerate() {
            if *kind
                != if (i + 1) % 6 == 0 {
                    AttentionKind::Full
                } else {
                    AttentionKind::Sliding
                }
            {
                return Err(invalid("unsupported layer schedule"));
            }
        }
        validate_quantization(root, count)?;
        Ok(config)
    }

    /// Names expected in the complete unified checkpoint. This includes
    /// vision and audio weights; the source index must match exactly.
    pub fn expected_tensor_names(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let add_matrix = |names: &mut BTreeSet<String>, prefix: &str| {
            for suffix in ["weight", "scales", "biases"] {
                names.insert(format!("{prefix}.{suffix}"));
            }
        };
        add_matrix(&mut names, "language_model.model.embed_tokens");
        add_matrix(&mut names, "embed_vision.embedding_projection");
        add_matrix(&mut names, "embed_audio.embedding_projection");
        add_matrix(&mut names, "vision_embedder.patch_dense");
        for suffix in ["patch_dense.bias", "pos_embedding"] {
            names.insert(format!("vision_embedder.{suffix}"));
        }
        for norm in ["patch_ln1", "patch_ln2", "pos_norm"] {
            for suffix in ["weight", "bias"] {
                names.insert(format!("vision_embedder.{norm}.{suffix}"));
            }
        }
        names.insert("language_model.model.norm.weight".into());
        for (i, kind) in self.layers.iter().enumerate() {
            let base = format!("language_model.model.layers.{i}");
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "layer_scalar",
            ] {
                names.insert(format!("{base}.{norm}"));
            }
            for projection in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                add_matrix(&mut names, &format!("{base}.{projection}"));
            }
            if *kind == AttentionKind::Sliding {
                add_matrix(&mut names, &format!("{base}.self_attn.v_proj"));
            }
        }
        names
    }

    fn text_tensor_layout(&self) -> (TensorLayout, BTreeMap<String, PackedGeometry>) {
        let mut tensors = BTreeMap::new();
        let mut packing = BTreeMap::new();
        insert_matrix(
            &mut tensors,
            &mut packing,
            "language_model.model.embed_tokens.weight".into(),
            self.vocabulary,
            self.hidden,
            4,
        );
        tensors.insert(
            "language_model.model.norm.weight".into(),
            TensorRequest::Float(vec![self.hidden]),
        );
        for (i, kind) in self.layers.iter().enumerate() {
            let base = format!("language_model.model.layers.{i}");
            let (kv_heads, head_dim) = match kind {
                AttentionKind::Sliding => (self.sliding_kv_heads, self.sliding_head_dim),
                AttentionKind::Full => (self.global_kv_heads, self.global_head_dim),
            };
            for name in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                tensors.insert(
                    format!("{base}.{name}"),
                    TensorRequest::Float(vec![self.hidden]),
                );
            }
            for name in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                tensors.insert(
                    format!("{base}.{name}"),
                    TensorRequest::Float(vec![head_dim]),
                );
            }
            tensors.insert(
                format!("{base}.layer_scalar"),
                TensorRequest::Float(vec![1]),
            );
            insert_matrix(
                &mut tensors,
                &mut packing,
                format!("{base}.self_attn.q_proj.weight"),
                self.query_heads * head_dim,
                self.hidden,
                4,
            );
            insert_matrix(
                &mut tensors,
                &mut packing,
                format!("{base}.self_attn.k_proj.weight"),
                kv_heads * head_dim,
                self.hidden,
                4,
            );
            if *kind == AttentionKind::Sliding {
                insert_matrix(
                    &mut tensors,
                    &mut packing,
                    format!("{base}.self_attn.v_proj.weight"),
                    kv_heads * head_dim,
                    self.hidden,
                    4,
                );
            }
            insert_matrix(
                &mut tensors,
                &mut packing,
                format!("{base}.self_attn.o_proj.weight"),
                self.hidden,
                self.query_heads * head_dim,
                4,
            );
            for (name, rows, cols) in [
                ("gate_proj", self.intermediate, self.hidden),
                ("up_proj", self.intermediate, self.hidden),
                ("down_proj", self.hidden, self.intermediate),
            ] {
                insert_matrix(
                    &mut tensors,
                    &mut packing,
                    format!("{base}.mlp.{name}.weight"),
                    rows,
                    cols,
                    8,
                );
            }
        }
        (
            TensorLayout {
                quantization_bits: 4,
                group_size: Some(64),
                tensors,
            },
            packing,
        )
    }
}

fn insert_matrix(
    tensors: &mut BTreeMap<String, TensorRequest>,
    packing: &mut BTreeMap<String, PackedGeometry>,
    name: String,
    rows: usize,
    cols: usize,
    bits: u8,
) {
    if bits == 8 {
        packing.insert(
            name.clone(),
            PackedGeometry {
                leading: vec![rows],
                bits,
            },
        );
    }
    tensors.insert(name, TensorRequest::Matrix { rows, cols });
}

/// Authenticate the complete unified checkpoint and retain the dense text
/// weights in their native packed representation. The modality weights are
/// authenticated but remain on disk until image/audio execution is wired.
pub fn load_verified_text(
    path: &Path,
    options: LoadOptions,
    verification: &CheckpointVerification<'_>,
) -> Result<(Gemma4UnifiedConfig, LoadedTensorSet), ModelError> {
    load_tensor_set_with_packing(
        path,
        options,
        verification,
        |root| {
            let config = Gemma4UnifiedConfig::from_json(root)?;
            let (layout, packing) = config.text_tensor_layout();
            Ok((config, layout, packing))
        },
        |name| {
            ["vision_embedder.", "embed_vision.", "embed_audio."]
                .iter()
                .any(|prefix| name.starts_with(prefix))
        },
    )
}

fn validate_quantization(root: &Value, count: usize) -> Result<(), ModelError> {
    let quant = &root["quantization"];
    if root["quantization_config"] != *quant
        || quant["group_size"] != 64
        || quant["bits"] != 4
        || quant["mode"] != "affine"
    {
        return Err(invalid("unsupported quantization recipe"));
    }
    let fields = quant
        .as_object()
        .ok_or_else(|| invalid("quantization object required"))?;
    if fields.len() != 3 + count * 3 {
        return Err(invalid("quantization override count"));
    }
    for layer in 0..count {
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            let key = format!("language_model.model.layers.{layer}.mlp.{projection}");
            if quant[&key] != serde_json::json!({"group_size":64,"bits":8}) {
                return Err(invalid(format!("unsupported {key} quantization")));
            }
        }
    }
    Ok(())
}
