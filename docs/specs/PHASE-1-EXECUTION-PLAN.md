# Phase 1 Execution Plan — Vertical Slice

**Status:** accepted 2026-11-06 at merged main `a4a17df`, with the final
candidate evidence and review recorded in [issue #9](https://github.com/LayerDynamics/alloy/issues/9)
and [the exit review](../acceptance/phase-1-exit-review.md). Epic #1 is closed.

Spec: SPEC-1 v1.10, 4.1 Phase 1
Duration: weeks 2–4 of M1, 2026-11-10 → 2026-12-03 (M1 target)
Owner: solo
Fallback: none for this phase. The Q2 binding decision is closed (DR-0001);
mlx-ffi, the vendored build, and CI all exist from Phase 0.

## Goal

One model family, one session, streamed chat end to end: `alloy chat` (TS
client) → daemon local JSON-RPC API → engine → quantized Qwen3 generating
tokens in-process from an mlx-community artifact.

## Memory-parity pull-forward (SPEC-1 v1.10)

oMLX-method memory parity is REQUIRED and blocks Mac E2E 13–14 until green:

- Live memory guard (tiers, soft/hard watermarks, wired policy)
- Quantized-resident Affine4 weights (no full-model f32 decode peak)
- Multi-model pin / TTL / LRU
- Hot RAM + cold SSD KV

Design and PR stack: `docs/designs/omlx-memory-method-parity.md`.
`alloyd` defaults to `--memory-guard balanced` rather than a fixed 8 GiB
admission budget.

## Scope (from the spec)

- Shared inference-infra crate: KV cache, RoPE, attention, sampling.
- Qwen3 family crate over the infra crate, registered by
  `config.json` architectures (B.5 trait).
- HF tokenizers (official Rust crate) for exact counting; minijinja for
  chat-template rendering (FR-9 — renderer pinned, template-hash identity
  checks).
- Agent supervisor skeleton: the turn loop reduced to
  user-message → render-and-count → generate → stream; no tools, no policy,
  no skills, no MCP (Phase 2+).
- SQLite session store: B.4 event log schema v1, append-only.
- Daemon `alloyd`: UDS JSON-RPC server exposing the B.6 Phase-1 chat/session
  streaming subset with verbatim B.6 method names (`session.*`,
  `sessions.resume`) and `api_version` negotiation.
- The public prefix-cache interface remains a stub for Phase 3. The required
  M10 pull-forward adds internal hot retention and actual native KV
  spill/restore; it does not implement general multi-session prefix sharing.
- Telemetry client (FR-35): in-memory anonymous-count collection, HTTPS/TLS
  flush, offline drop, failure-isolated, plus the initial event schema.
- Read-only `alloy monitor`: live system-wide CPU, unified RAM, swap and
  supported Apple GPU/Neural Engine measurements alongside the daemon's
  live memory ledger, pressure and execution state. This user-requested
  observability slice is specified in `docs/designs/live-monitor.md`.
- User-requested first-run workflow for the existing Qwen3 starter profile:
  standalone `alloy setup`, explicit pinned-model provisioning, foreground
  `alloy start`, and read-only startup-readiness `alloy doctor`. The source
  checkout builds its current daemon and validates API readiness. This narrow
  bootstrap is specified in `docs/designs/startup.md`; it does not implement
  the general model registry, release-binary distribution, or the full Phase-5
  environment/wired-limit doctor report.

## Explicitly out of scope (do not build)

Tool registry, policy engine, MCP client, skills, plugins, compaction,
general multi-session prefix-cache sharing, additional families, oMLX adapter, general-purpose
TUI beyond the read-only live monitor, the TS SDK
as a published package (the CLI's internal client library is the seed for
it), the conversion CLI.

## File set (exact, everything Phase 1 creates or extends)

crates/mlx-ffi/ existing, unchanged except pin bumps
crates/inference-infra/ KV cache, RoPE, attention, sampling
src/{kv_cache,rope,attention,sampling}.rs
tests/infra_cpu.rs named tests, CPU-backend MLX
crates/families/qwen3/ Qwen3 family crate
src/{loader,forward,decode,registry}.rs
tests/{forward_cpu.rs,template.rs}
fixtures/tiny-qwen3/ synthetic small config + weights, CI-sized
crates/engine/ engine core
src/{api.rs,registry.rs,scheduler.rs,cache.rs,cache_identity.rs,admission.rs,tiered_kv.rs}
tests include named W3 acceptance coverage (`stream_events_order`,
`admission_estimate`, `cache_stub_interface` over the real cache,
`engine_traits_documented`)
crates/harness-core/ supervisor skeleton, context, session store
src/{supervisor.rs,context.rs,store.rs,telemetry.rs}
tests/{events.rs,resume.rs,pause_resume.rs,supervisor_turn.rs,telemetry.rs,token_count.rs}
B.4 sessions table DDL (pinned here; SPEC B.4 deferred the pin to this plan):
  CREATE TABLE sessions (
    session_id  TEXT PRIMARY KEY,
    status      TEXT NOT NULL,   -- active | paused | completed
    created_ts  INTEGER NOT NULL, -- unix epoch ms
    updated_ts  INTEGER NOT NULL,
    profile_id  TEXT NOT NULL
  );
  CREATE TABLE meta (
    schema_version INTEGER NOT NULL,
    spec_version   TEXT NOT NULL
  );
W4 `session_resume_restart` proves durable history by dropping and reopening
the SQLite store at the same path (daemon process restart remains W5 / test 14).
crates/alloyd/ daemon binary + lib
src/{main.rs,lib.rs,boot.rs,rpc.rs,server.rs,service.rs}
tests/rpc_surface.rs (`rpc_surface_v1`, `stream_events_order`)
B.6 Phase-1 wire contract (pinned here; SPEC B.6 deferred schemas/errors/api_version):
  Framing: Unix domain socket; newline-delimited JSON-RPC 2.0 (one object/line).
  Default socket: ~/.alloy/alloyd.sock (mode 0600); default DB: ~/.alloy/sessions.sqlite.
  Every request MUST include api_version; Phase 1 accepts only api_version=1.
  Implemented methods: session.create, session.send (streams session.event
  notifications then a final response), session.pause (cancels in-flight
  generation first), session.resume (paused→active only), sessions.resume
  (historical reload after store/daemon reopen), daemon.status (sessions_active
  from store; models_resident/memory_reserved from boot), daemon.metrics
  (live ledger/execution and explicitly aged native residency/pressure
  snapshots; see `docs/designs/live-monitor.md`).
  Production `alloyd` requires `--artifact` for local corpus profile
  `qwen3-4b-4bit`; protocol tests use FixtureEngine only.
  Stream notify shape: {"jsonrpc":"2.0","method":"session.event",
  "params":{"session_id","event","body"}} where event is text_delta |
  tool_call_delta | runtime_warning | generation_completed | request_failed.
  JSON-RPC codes: -32600/-32601/-32602/-32603; application -32000 with
  error.data.kind in {unsupported_api_version, session_not_found,
  session_not_active, invalid_params, engine_failed, unsupported_in_phase1}.
  Informal plan prose that said sessions.* meant the B.6 session.* surface;
  wire names follow Appendix B.6 verbatim.
ts/cli/ TypeScript CLI, Node 26.13.0 pin from DR-0001
src/{main.ts,chat.ts,rpc-client.ts,args.ts,render.ts,settings.ts,setup.ts,model.ts,daemon.ts,doctor.ts}
src/{host-metrics.ts,powermetrics.ts,monitor.ts,monitor-types.ts,monitor-render.ts,monitor-history.ts}
models/starter-model.json (same frozen Qwen3 identity as bench/corpus/models.json)
test/{args,render,settings,settings-paths,setup,model,daemon,doctor,main,monitor,monitor-history,monitor-publication,host-metrics,powermetrics,rpc-client,rpc-client-malformed}.test.ts
scripts/{qwen3_end_to_end_stream,session_restart_real_model}.sh
scripts/real-model-acceptance.mjs (candidate-bound CLI/RPC/restart driver)
scripts/m9_large_model_acceptance.sh (repository root; real 4B/14B driver)
crates/engine/examples/m9_large_model_acceptance.rs
package.json / bin/alloy.js
docs/specs/PHASE-1-EXECUTION-PLAN.md this document
docs/events/telemetry-v1.json initial event schema
.github/workflows/ci.yaml runs hosted Linux and isolated hosted Apple-Silicon lanes for pull requests and reviewed `main` revisions, including `harness-core` and `alloyd` (`--all-targets` / `--doc`). Pull requests run the complete source-level native suites on a fresh Mac without persistent credentials, mounts or writable cross-run caches. The administratively restricted persistent Mac lane runs after pushes to `main` or manual dispatches from `main`; it also runs real-model tests 13–14 and the M9 large-model driver, with evidence uploaded on success or failure. Missing artifacts fail acceptance. Actual results are indexed in `docs/acceptance/phase-1-exit-review.md`.

## Named tests

| # | Test (as named in code) | Proves | Lane |
| --- | --- | --- | --- |
| 1 | `infra_cpu_ops` | KV cache, RoPE, attention, sampling correct on CPU-backend MLX | Linux CI |
| 2 | `qwen3_forward_cpu` | synthetic tiny-Qwen3 forward matches captured reference logits within FR-8 tolerances (2e-2 abs / 1e-2 rel) | Linux CI |
| 3 | `chat_template_render` | minijinja renders the Qwen3 chat template; template-hash identity is stable across renders | Linux CI |
| 4 | `token_count_exact` | render_and_count returns HF-tokenizer counts for fixed fixtures | Linux CI |
| 5 | `events_append_only` | B.4 schema v1: gapless per-session seq, monotonic ids, events survive reopen | Linux CI |
| 6 | `session_resume_restart` | a session appends, store handle drops, same DB reopens, history intact (W4); full `alloyd` process restart is W5 / Mac test 14 | Linux CI |
| 7 | `rpc_surface_v1` | B.6 subset: apiversion negotiation, method dispatch, error kinds on bad requests | Linux CI |
| 8 | `stream_events_order` | mocked/fixture engine over UDS: text_delta ordering, pause-cancel → request_failed | Linux CI |
| 9 | `telemetry_schema_conforms` | emitted events validate against docs/events/telemetry-v1.json; anonymity invariants hold (no prompts, paths, or model identifiers) | Linux CI |
| 10 | `telemetry_offline_drop` | unreachable endpoint drops counts, never queues, never affects sessions | Linux CI |
| 11 | `admission_estimate` | estimate_memory within 20% of measured for the synthetic model | Linux CI |
| 12 | `cache_stub_interface` | prefix-cache stub exists behind the B.1 interface and reports unimplemented | Linux CI |
| 13 | `qwen3_end_to_end_stream` | Candidate-built CLI/daemon emits multiple incremental deltas before one terminal event; decoded text matches the final result | Mac |
| 14 | `session_restart_real_model` | Recovered user/assistant history survives a real daemon restart; resumed generation imports actual SSD KV into the new native instance | Mac |
| 15 | `engine_traits_documented` | rustdoc builds with zero missing-doc lints on engine public traits; engine API version constant present | Linux CI |

Test 11 is a computed here from the NFR "measured memory within 20% of
estimates"; the 20% band is calibrated in Phase 5 where admission lands
fully — Phase 1 only proves the estimate exists and is honest for one model.

## Exit criteria mapping (spec → deliverable)

| Spec exit criterion | Closed by |
| --- | --- |
| `alloy chat` streams tokens from quantized Qwen3, in-process | Test 13 |
| A session survives a process restart | Tests 6, 14 |
| Engine API traits documented and versioned | Test 15 + B.1 version constant |
| Vendored-build reproducibility verified twice | Phase 0 test 11 in CI — two green CI runs post-corpus-freeze satisfy this |
| Telemetry emits anonymous counts per the initial event schema | Tests 9, 10 + `docs/events/telemetry-v1.json` |

M9 additionally requires the frozen 4B/14B acceptance driver; M10 requires
native KV spill/restore evidence, distinct from the SQLite history assertion.
The [exit review](../acceptance/phase-1-exit-review.md) binds each gate to its
commit and run. The [Phase 2 plan](PHASE-2-EXECUTION-PLAN.md) records the next
scope, exact file set, named tests, and sequencing.

The following distribution slice makes Homebrew the primary install path:
one commit-pinned source formula packages the existing CLI, matching daemon,
Metal kernels and unprivileged monitor with managed toolchains. It is tracked
in [the Homebrew design](../designs/homebrew.md), separate from this completed
runtime acceptance. It does not publish npm/Cargo packages or complete
release-binary automation, Phase 2 tools, or the telemetry release prerequisites.

## Work items

| ID | Item | Budget |
| --- | --- | --- |
| W1 | `inference-infra` crate, test 1 | 3 d |
| W2 | Qwen3 family crate + tiny fixture + tests 2–3 | 5 d |
| W3 | Engine core: B.1 trait, registry, scheduler (single session), admission estimate, cache stub | 4 d |
| W4 | `harness-core`: context builder (render_and_count; inherit the existing minijinja workspace pin), session store, telemetry client + schema | 4 d |
| W5 | `alloyd`: UDS JSON-RPC server, B.6 subset, tests 5–10 | 3 d |
| W6 | `ts/cli`: `alloy chat` + internal RPC client | 2 d |
| W7 | CI extension: unit/mocked lanes for the new crates; Mac integration tests 13–14 | 2 d |
| W8 | Exit-criteria review against this plan; Phase 2 plan drafted | 1 d |

Total 24 working days against 16 calendar weeks-days remaining before
2026-12-03; the slack is deliberate — family-crate forward-pass work (W2) is
the item most likely to absorb it, per risk R3/R4 in the spec.

## Notes and boundaries

- The tiny-Qwen3 fixture keeps test 2 CI-sized; the real pinned artifact
  (corpus profile `qwen3-4b-4bit`) runs only on the Mac lane. Reference
  logit vectors are captured from eager-mode execution and committed with
  the fixture, per FR-8.
- Completed dependency prerequisite: minijinja is exact-pinned to
  `=2.12.0` in the root `Cargo.toml`, with version `2.12.0` recorded in
  `Cargo.lock`. Qwen3 was the first consumer; DR-0001 records the decision
  under issue #10. This is not pending harness-core work.
  When harness-core adopts the renderer, inherit it with
  `minijinja = { workspace = true }`; do not introduce another version
  or repeat the pinning task.
- The privacy policy is published before the first tagged 0.x pre-release
  that emits — it is not required for Phase 1 merge, but the schema
  (`docs/events/telemetry-v1.json`) is, and it must contain the anonymity
  invariants as machine-checkable constraints.
- No performance work. The corpus is frozen; Phase 5 does the optimizing,
  and premature tuning now would be unmeasured.
