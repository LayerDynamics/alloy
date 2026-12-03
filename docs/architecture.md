# Runtime architecture

The inference engine budgets memory before admitting work and keeps watching
pressure during execution. It can shrink prefill chunks, reclaim idle cache,
pause admission and cancel active work under emergency pressure. Model
weights, native KV buffers and temporary workspaces participate in the shared
admission system. This is designed for Apple Silicon's unified memory;
it does not guarantee that every model or workload will fit.

The context engine counts the rendered prompt with the selected tokenizer.
When a conversation no longer fits, it builds and verifies a structured
checkpoint, checks the resulting prompt against the context budget and then
commits the checkpoint. The complete session history remains in SQLite.
Tool-result batches are checked before tool effects begin.

The engine library also implements pooled model residency, idle expiry and
pinning. The current daemon registers one profile at startup; the CLI does
not provide a multi-model registry or live model switching.

## Model support

| Path | Profiles | Source of the claim |
| --- | --- | --- |
| Guided `alloy start` | Pinned Qwen3-4B-4bit | [CLI default profile](../ts/cli/src/settings.ts) and [artifact selection](../ts/cli/src/model.ts) |
| Direct native daemon | Qwen3-4B-4bit; Llama 3.1 8B in pinned 4-bit and 8-bit profiles | [Production boot gate](../crates/alloyd/src/boot.rs) |
| Native implementation, qualification required for production | Qwen3-14B/Coder, SmolLM3, Phi, Ministral, Gemma 3/4, Qwen3.5 and Ornith | [Registered profiles and boot gate](../crates/alloyd/src/boot.rs), [native loader](../crates/engine/src/backends/qwen/loading.rs) and [qualification catalog check](../crates/alloyd/src/qualification.rs) |

The gated profiles have native implementations, but production startup
requires a packaged qualification catalog matching the source, model,
host and measured context configuration. A family implementation or a passing
unit test alone does not qualify a model. The [14-profile fixture inventory](../scripts/ci/m3_native_numerical.py)
names the required test paths; its presence is not a passing result. Check the
profile's terminal matrix index, receipts and packaged catalog before claiming
qualification. See the
[native validation guide](../scripts/ci/README.md) and
[direct daemon setup](api.md#run-the-daemon-directly).

### Model roadmap

Native implementations for the text profiles below are already integrated.
These are implemented paths with qualification gates,
not merely planned family names. Most of the additional decoders live under
`crates/inference-infra/src/decoder/` and use the shared adapter under
`crates/engine/src/backends/qwen/`; they do not each have a separate crate in
`crates/families/`.

The [project spec, FR-4a and Phase 3](specs/SPEC-1-mlx-agent-harness.md.md#phase-3-context-compaction-and-local-model-families)
requires native implementation and initial qualification of every named text
family at M3. Ornith is a mandatory gate in its own right; upstream Qwen3.5
does not replace it. The [Phase 3 plan and its amendments](specs/PHASE-3-EXECUTION-PLAN.md)
name these 14 text profiles. This matrix is one part of the model roadmap:

| Family | Required profiles |
| --- | --- |
| Qwen3 | 4B and 14B, both 4-bit |
| Qwen3-Coder | 30B-A3B-Instruct, 4-bit |
| Llama 3.1 | 8B-Instruct, 4-bit and 8-bit |
| Gemma 3 | 4B and 12B text instruct, both 4-bit |
| Gemma 4 | E4B-it, 4-bit |
| Ornith | 1.5-9B, 4-bit |
| Qwen3.5 | 0.8B, 4-bit |
| Phi | Phi-4-mini-instruct, 4-bit |
| SmolLM | SmolLM3-3B, 4-bit |
| Mistral/Ministral | Ministral-3-3B-Instruct-2512, 4-bit and 8-bit |

This is the required qualification matrix, not a statement that all profiles
have passed. The current startup paths are listed above.

The spec also defines these later integrations in FR-4b, FR-10 and FR-12:

| Use | Planned models | Phase |
| --- | --- | --- |
| Vision and OCR | Qwen2.5-VL, mlx-community 3B/7B class artifacts | 7 |
| Speech recognition | Whisper large-v3-turbo | 7 |
| Speech generation | Kokoro-82M, with bf16, 8-bit and 4-bit artifacts | 7 |
| Speculative decoding | Qwen3-0.6B drafting for Qwen3-4B, using a shared tokenizer | 5 |
| Embeddings and reranking | FR-10 names the capability without naming models | 7, if time permits |

These are planned integrations, not currently available daemon features.
Each needs its own implementation and conformance checks. The spec targets
V1 for these features, with recorded deferrals allowed for its SHOULD-level
requirements. The native text families above are required independently.

### Model sources, backends and extensions

The spec also covers model integration beyond the named profiles:

| Integration | Requirement and scope | Source |
| --- | --- | --- |
| HF-style model directories | Load supported architectures from local or downloaded config, safetensors and tokenizer files; load mlx-community artifacts directly | FR-1, FR-7 |
| Checkpoint conversion | Required build-time conversion tool with configurable bit width, group size and tensor exclusions; records the recipe hash. Using the tool is optional, and inference never requires Python | FR-6; Phase 7 |
| oMLX backend | Optional backend selected per profile, using a pinned oMLX release and its local OpenAI/Anthropic-compatible API; SHOULD-level delivery | FR-5; Phase 6 |
| Larger model classes | Capacity planning includes 16–20B and 30B-class models, and 70B-class models or MoE on larger-memory Macs. These are sizing targets, not additional named or qualified profiles | Appendix D |
| Quantized execution | Preserve quantized matmuls and quantized KV where the family supports them, subject to conformance | FR-11 |
| LoRA adapters | Possible inference-time adapters over a base artifact; COULD-level, not required for V1 | FR-34 |
| GGUF/llama.cpp backend | Possible fallback in a later minor version; COULD-level, not required for V1 | FR-33 |

The [capacity table](specs/SPEC-1-mlx-agent-harness.md.md#appendix-d-capacity-model)
includes 4-, 6- and 8-bit model classes across RAM tiers. Those planning rows
do not promise that every architecture, quantization or context length will run.
The spec explicitly rejects a universal architecture-support promise.

The earlier plans explain the sequence: [Phase 0](specs/Phase%200%20Execution%20Plan.md)
froze the original five-profile benchmark corpus;
[Phase 1](specs/PHASE-1-EXECUTION-PLAN.md) established the first Qwen3 chat path;
[Phase 2](specs/PHASE-2-EXECUTION-PLAN.md) and its
[W4 plan](specs/PHASE-2-W4-EXECUTION-PLAN.md) define tools and policy.
The [Llama implementation plan](specs/ISSUE-52-LLAMA3.md) requires both frozen
Llama quantizations to use the shared engine, daemon, context, policy and cache
pipeline. Those earlier phase boundaries do not narrow the amended M3 scope.

The current daemon exposes sessions, tool approvals, loaded skill instructions
and model capabilities. MCP management, automation management and filesystem
skill discovery are not available through its RPC API yet.

## Project layout

| Path | Purpose |
| --- | --- |
| `crates/mlx-ffi/` | Rust bindings to the vendored MLX runtime |
| `crates/inference-infra/` | Shared model loading, attention, sampling and cache code |
| `crates/families/` | Native model-family implementations |
| `crates/engine/` | Inference scheduling, memory admission and model backends |
| `crates/harness-core/` | Agent loop, tools, policy, sessions and telemetry |
| `crates/alloyd/` | Daemon and local JSON-RPC server |
| `ts/cli/` | Terminal client, setup and monitoring |
| `vendor/` | Pinned native dependencies; see [PINS.md](../PINS.md) |
| `bench/corpus/` | Pinned models and benchmark scenarios |
| `docs/` | User guides, design references and development records |
