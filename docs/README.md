# Alloy documentation

New to Alloy? Start with [Getting started](getting-started.md). It covers
installation, choosing a model, starting a conversation and common setup
problems.

## Using Alloy

- [Getting started](getting-started.md) — install, configure a model and chat.
- [System monitor](monitor.md) — read system load, accelerator activity and
  model residency, or export measurements as JSON.
- [Tool configuration](tools/configuration.md) — configure filesystem, shell
  and HTTP access, approvals and local plugins in the current source build.
- [Local API](api.md) — connect a client and manage session skills.
- [Security policy](../SECURITY.md) — report vulnerabilities and understand
  the project's security scope.

## Developing Alloy

- [Contributor setup](contributing.md) — build and run the
  CLI and native daemon from a checkout.
- [CI and the local runner](ci-parallel-verification.md) — required checks,
  runner location and Mac job scheduling.
- [Native model validation](../scripts/ci/README.md) — run numerical and
  behavioral fixtures, interpret results and retain model evidence.
- [Dependency pins](../PINS.md) — versions and hashes for native dependencies.

- [Runtime architecture and model support](architecture.md) — memory, context,
  native profiles and the project layout.

## Design references

These documents describe implementation details and the behavior contributors
need to preserve:

| Area | Reference |
| --- | --- |
| Installation and packaging | [Homebrew](designs/homebrew.md) |
| Startup and model setup | [Startup](designs/startup.md) |
| Hardware monitoring | [Live monitor](designs/live-monitor.md) |
| Memory and persistent KV cache | [Tiered KV](designs/tiered-kv.md) |
| Plugin protocol and hooks | [Tool hooks](plugins/tool-hooks-v1.md) |
| Native process ownership | [macOS broker recovery](plugins/macos-broker-recovery.md) |
| Telemetry | [Telemetry](designs/telemetry.md) |

## Plans and validation records

The [specification](specs/SPEC-1-mlx-agent-harness.md.md) defines the project
requirements. The [Phase 3 plan](specs/PHASE-3-EXECUTION-PLAN.md) tracks context
management and native model-family work.

[Acceptance reviews](acceptance/) record the candidate revisions, checks and
limitations at the time of each review. Use those revisions when reproducing
an older result; a historical pass does not qualify every later build or model.
[Decision records](decisions/) explain the reasoning behind specific interfaces
and constraints.
