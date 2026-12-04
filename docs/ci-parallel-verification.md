# CI and the local runner

Alloy validates the CLI, Linux build, native Mac runtime and installed package
in GitHub Actions. Linux work runs in parallel. Pull requests use a fresh
GitHub-hosted Apple-Silicon Mac; trusted `main` work that needs pinned models or
installed-package state uses the persistent Mac and queues when it is busy.

## Required checks

| Job or check | What it covers |
| --- | --- |
| Linux foundation | Dependency pins, corpus, bindings and inventory |
| Linux reproducibility | Two clean native builds |
| Linux engine/native | Tool registry, MLX, inference infrastructure and model engine |
| Linux core/acceptance | Harness, daemon, linting and builtin/plugin acceptance |
| `linux-arm64` | Requires all four Linux jobs to pass |
| `mac-pr-native-isolated` | Exact PR head, CLI and complete native workspace on an isolated hosted Apple-Silicon Mac |
| `mac-core` | Approval/storage, native workspace and builtin/plugin acceptance |
| `mac-installed-and-real-model` | Homebrew installation and real-model regressions |
| `mac-metal` | Requires isolated PR-native success or both trusted-main persistent jobs |
| `approval-storage-macos-arm64` | Requires isolated PR-native success or trusted-main approval/storage evidence |
| `approval-storage-macos-standalone` | Separate native approval/storage collection |

The hosted Mac job runs the exact head of every pull request without persistent
credentials, host mounts or cross-run writable caches. Its aggregate checks
require the native job to succeed and each persistent prerequisite to be
skipped. The persistent Mac shards run only for pushes to `main` and manual
dispatches from `main`; their trusted-main aggregates require every shard to
pass. Unsupported dispatch refs fail the aggregates.

Mac jobs check out either the exact PR head on the isolated runner or the
reviewed `main` push/dispatch SHA on the persistent runner, with full history
and recursive submodules. Linux PR jobs may check out GitHub's synthetic merge
commit. Evidence records the checkout and candidate identities so reviewers
can identify which source was tested.

The persistent runner must be placed in the administratively restricted group
and environment described in the [persistent macOS runner access policy](security/persistent-macos-runner-policy.md).
That external setup is a prerequisite, not something workflow YAML can prove.

## Runner location and service commands

The local Alloy runner lives in `.local-runner/` inside the canonical checkout.
Its credentials, disposable `_work` checkout, build caches, distributions and
service logs stay there. The directory is ignored by Git. Edit source in the
canonical checkout, not the runner's disposable checkout.

From the repository root:

```bash
scripts/ci/runner-service.sh status
scripts/ci/runner-service.sh start
scripts/ci/runner-service.sh stop
```

The pre-push hook uses this service command by default. It manages an existing
registered runner; see the [README setup instructions](../README.md#local-pre-push-checks)
for prerequisites. Service configuration is written and loaded directly from
`.local-runner/launchagent.plist`. No global wrapper, external LaunchAgents
file or symlink is needed. After login, run `start` or let pre-push start the
service. Keep runner installations inside this repository.

## Mac scheduling and prerequisites

Persistent native jobs use the
`[self-hosted, macOS, arm64, alloy-persistent-trusted]` labels and the
`persistent-macos` environment. A runner must have the pinned Rust and Node
toolchains, Xcode/Metal, Homebrew and configured local model artifacts,
including the large-model memory fixtures. The organization runner group must
restrict access to the three protected-main workflow references before the
custom label is added to a live runner.

The PR-native job uses `macos-15`, asserts `arm64`, and intentionally has no
model volume or shared cache. It runs the CLI and complete source-level native
suites. Hardware/model-profile observations, real 4B/14B execution, M9 memory
acceptance and installed Homebrew checks remain required on trusted `main`.

One runner executes the jobs serially. Running native jobs concurrently
requires separate physical Macs with isolated workspaces, model-memory
resources and Homebrew installations. Adding runner processes to one Mac does
not provide that isolation.

The approval/storage collector inside `mac-core` runs six named approval and
storage gates, Rust provenance vectors, source capture, workspace checks and
Clippy, serial workspace tests, doctests, strict rustdoc and parallel harness
tests. A further parallel invocation covers tool-registry, inference-infra,
qwen3, engine and alloyd. MLX tests remain serial. Builtin/plugin collectors
and installed/model acceptance remain required.

## Host lease and cleanup

Cooperating Mac steps share the advisory lock at
`/tmp/alloy-ci-mac-host.lock`. The approval/storage collectors and manual native
observations use the same lock. It coordinates participating jobs on one
physical host; it does not coordinate unrelated processes, older branches
without the lock, an administrator replacing the file or conflicting runner
workspaces. Each step must stop and join the resource-using children it starts
before returning successfully.

Mac acceptance uses `mac_locked_step.py --verify-clean-failure`. An ordinary
failure with status 1–123 keeps its nonzero result and red GitHub check. The
wrapper may release the host only after a bounded three-second settling
period and two consecutive clear snapshots. Both snapshots must show no new
surviving process in the runner's macOS resource coalition and no newly running
user-submitted launchd service in its GUI or user domain relative to the
pre-step snapshot. Detached children, reused PIDs, cross-user descendants,
running launchd services and failed inspection all prevent release. Idle
registrations, Apple system agents and runningboard-managed apps do not count
as CI processes.

After verified cleanup, the wrapper records `alloy-ci-result` with the original
exit code and `cleanup=verified`, then writes the clean lease under the lock.
The approval/storage collector uses the same inspection helper and reports
its terminal test verdict in a separate step. Direct wrapper invocations keep
strict failure behavior unless `--verify-clean-failure` is supplied.

Signals, interruption, reserved timeout/launch statuses of 124 or above, a
killed wrapper or uncertain cleanup leave the lease dirty. Later locked steps
refuse to run. The Homebrew cleanup step uses strict `--cleanup`, which cannot
clear a preexisting dirty lease. A signal arriving after successful child
reaping during the clean-record write can still leave a clean marker.
The CI and approval/storage workflows queue new revisions instead of canceling
active jobs, because cancellation during a locked Mac step intentionally leaves
the lease dirty.

To recover a dirty lease, inspect the host and confirm no CI work or
descendants remain. Reset the marker only while holding the same exclusive
file lock. Do not delete or replace the lock file while jobs may be running.

The Homebrew, source-snapshot and installed-smoke drivers also supervise their
own process groups. They retain the direct child with `waitid(WNOWAIT)` until
the original group has been killed and checked, then reap it. Control messages
use a private descriptor. Missing cleanup confirmation is an error. This
requires a Python 3 interpreter with `os.waitid` and `os.WNOWAIT`. Deliberately
detached descendants and an unexpectedly killed supervisor are outside that
group-cleanup guarantee.

Builtin/plugin steps can run after an earlier failure if source cleanup
succeeded and the job was not cancelled. Installed acceptance steps have
independent failure scheduling. Evidence uploads run after failures; missing
required artifacts fail the upload.

## Build caches and evidence

The hosted PR job starts on a fresh VM and configures neither `actions/cache`
nor setup-node caching. It stores only per-run identity and command logs in an
uploaded artifact; missing evidence fails the job. Its source checkout and
local build products are discarded with the VM.

Mac source cleanup retains only the root `target/` Cargo cache. It resets
tracked files to the selected candidate and removes other ignored or untracked
source paths. Previous builtin, plugin and Phase 1 evidence under `target/`
is removed before a new gate can upload artifacts. Uploads from that directory
require successful source cleanup, even if checkout or host admission failed.
Later test failures still retain the current run's evidence.

Cargo's normal source, toolchain and dependency checks remain enabled. Normal
MLX builds use checked-in bindings; the pinned Linux binding check explicitly
enables `regenerate-bindings`. Keeping that optional dependency out of normal
builds avoids unnecessary CMake/Metal rebuilds across package selections.

Homebrew acceptance builds a fresh installation. It retains Cargo dependencies
under `HOMEBREW_CACHE/alloy-cargo`, checks them with locked offline fetch first
and fetches online on a miss. The CI driver prepares that cache with the pinned
toolchain and records the Cargo version, lockfile digest, commands and cache
state. Compilation still uses a fresh Homebrew target directory. The original
build tree is made unavailable before installed-package tests run.

## Timing

Report the complete workflow time, including queueing, dependency preparation,
builds, model loading and uploads. Also report individual job durations and
lease waits when diagnosing contention. Cold caches, network outages and
runner capacity can all change the result; request timeouts are not a total
workflow deadline.

The isolated PR-native job does not consume the persistent Mac queue. Earlier
measurements of persistent native jobs do not establish hosted-runner duration.
For model-validation and reserved-window timing tools, see the [native
validation guide](../scripts/ci/README.md).
