# Local API

The CLI communicates with `alloyd` over a local Unix socket using newline-delimited
JSON-RPC messages with `api_version=1`. The daemon runs the inference engine
and agent loop in the same process.

This reference describes the current source. The pinned Homebrew preview can
have an older API; use the [contributor setup](../README.md#contributor-checkout)
when working with the methods below.

For the full interface requirements, see the
[specification](specs/SPEC-1-mlx-agent-harness.md.md). The server's method dispatch
is in [`crates/alloyd/src/service.rs`](../crates/alloyd/src/service.rs).

## Session skills

Use `session.skill.load` to attach or replace instructions on an existing
session:

```json
{"jsonrpc":"2.0","id":1,"api_version":1,"method":"session.skill.load","params":{"session_id":"SESSION_ID","name":"review","instructions":"Summarize the changes before reviewing them."}}
```

Loading the same name replaces its active instructions on subsequent turns.
The previous versions remain in session history, and skills survive restart
and compaction. Skill instructions do not change tool policy or grant access
to additional resources. This method accepts instruction text; it does not
discover skill files on disk.

## Resume a session

`alloy chat --resume SESSION_ID` selects a saved session through the
`sessions.resume` RPC, which returns its status and original events. The
separate `session.resume` RPC changes a paused session back to active;
selecting a session in the CLI does not perform that state transition.

Both text and tool context reconstruction project saved skill instructions
and compaction checkpoints. Model-change events remain unsupported during
reconstruction.

## Model capabilities

Query `models.capabilities` with an `artifact_id` to inspect a loaded model's
capabilities. `supports_prefix_reuse` means that exact prefix reuse is supported
and a retention path is enabled. It does not promise a cache hit: quotas,
eviction, available memory and prompt identity still determine reuse.

## Tools and approvals

The daemon owns tool configuration and policy evaluation. Clients can respond
to approval requests, but cannot change policy through an approval RPC.
See [Tool configuration](tools/configuration.md) for startup options and the
approval flow.

## Run the daemon directly

For native-daemon development, launch the checkout's binary with an explicit
model and corpus manifest:

```bash
cargo run --locked -p alloyd -- --artifact /path/to/qwen3-4b-4bit --profile qwen3-4b-4bit --corpus-models bench/corpus/models.json
```

The daemon accepts `--memory-guard` with `safe`, `balanced`, `aggressive` or
`custom`; the default is `balanced`. See the
[memory design](designs/omlx-memory-method-parity.md) for the admission and
pressure rules.
