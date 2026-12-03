# Parallel CI verification

The CI workflow runs Linux foundation, reproducibility, engine/native, and
core/acceptance checks as separate jobs. The existing `linux-arm64` check
succeeds only if all four jobs succeed. Reproducibility still performs two
clean builds; it does not reuse a build from another shard. Linux W4 and W5
collectors retain their own candidate identifiers and artifacts.

On macOS, `mac-core` runs the approval/storage, native, and W4/W5 checks and
`mac-installed-and-real-model` runs the installed Homebrew and real-model
regressions. The existing `mac-metal` check requires both. Both jobs use the
same self-hosted macOS ARM64 runner labels and check out the exact PR head
(or push/dispatch SHA), with full history and recursive submodules. W3/W4/W5
records and installed/model evidence all use that same Mac candidate.
Fork pull requests retain the existing restriction against running on these
self-hosted machines.

Two *separate physical* Apple Silicon Macs are required to run these macOS
jobs concurrently. Each eligible runner must satisfy all prerequisites for
either job: the pinned Rust and Node toolchains, Xcode/Metal, Homebrew, and the
configured local model artifacts, including the M9 models. Runner workspaces,
model-memory resources, and Homebrew installations must be isolated. Registering
multiple runner processes on one Mac does not provide that isolation. With one
eligible runner, GitHub queues the macOS jobs and runs them serially.
For pull requests, the complete approval/storage collector runs inside
`mac-core`. It supplies six named W3 gates, Rust provenance vectors, full source
sections, workspace check/Clippy, serial workspace all-target tests, workspace
doctests, strict workspace rustdoc, and parallel harness tests. One additional
parallel all-target invocation covers tool-registry, inference-infra, qwen3,
engine, and alloyd, preserving their previous test schedules. MLX remains serial.
W4/W5 collectors and the installed/model job remain required. A lightweight
`approval-storage-macos-arm64` aggregate succeeds only if core and its mandatory
approval evidence upload succeeded; failure, cancellation and skip fail closed.
The separate workflow retains Linux PR evidence and also runs its standalone
Mac collector on same-repository PRs, manual dispatches and its configured
push trigger. It does not skip the Mac collector on same-repository PRs.
On one Mac this third job queues behind the other Mac work; previous timing
measurements with only two native jobs do not qualify this expanded schedule.

Cooperating macOS CI shell steps also take an advisory lock at
`/tmp/alloy-ci-mac-host.lock`, shared by runner users on that host. The
approval/storage collector, including standalone runs, uses the same lock. It serializes locked steps if
multiple runner agents happen to share a Mac; separate machines have separate
locks. This coordinates trusted jobs, not other host processes, an administrator
changing the lock file, or conflicting runner workspaces. Do not rely on it to
turn one Mac into two independent machines.

The local Alloy runner installation lives in the canonical checkout at
`.local-runner/`, including credentials, its disposable `_work` checkout,
build caches and service logs. This directory is ignored by Git. Manage the
service with `scripts/ci/runner-service.sh status|start|stop`; the pre-push hook
uses this repository-owned command by default. Service installation and launchd
bootstrap use the plist inside `.local-runner/` directly, with no LaunchAgents
file, symlink or global wrapper outside the repository. After login, run the
service's `start` command or let pre-push start it. Do not create
another runner installation outside this repository. Development source edits
still belong in the canonical checkout, never the disposable CI checkout.

The Homebrew CI, source-snapshot, and installed-smoke drivers use a separate
process supervisor instead of signaling numeric process groups from Node. The
supervisor retains its direct child with `waitid(WNOWAIT)` until it has killed
and checked the original process group, then reaps it. Control messages use a
private descriptor; a missing cleanup result is an error, not evidence that
descendants exited. The helper requires a Python 3 interpreter exposing
`os.waitid` and `os.WNOWAIT`; it probes an absolute interpreter path and fails
closed if unavailable. Python startup is isolated, and loader injection
variables are removed from the supervisor environment while the intended target
environment is relayed privately. Deliberately detached descendants and an
unexpectedly killed supervisor are outside the group-cleanup guarantee.
Every successful step must stop and join the resource-using descendants it
starts before returning. A detached child that closes inherited descriptors
can survive a successful step, and the lock alone cannot detect it. Treat
physical runner exclusivity and each script's cleanup contract as prerequisites
for accepting timing and resource measurements.

Mac CI uses `mac_locked_step.py --verify-clean-failure` for both PR
lanes, standalone approval/storage collection and manual native observations.
When a step exits with an ordinary nonzero status (1 through 123), the wrapper
allows up to three seconds for transient processes to settle, and requires two
consecutive clear runner-account process snapshots. Each must contain no new surviving
process relative to the snapshot taken under the lease before launch.
Detached children, reused process IDs and unrelated new account processes
prevent release. Failed inspection also prevents release.

After verified cleanup the wrapper logs `alloy-ci-result` with the original
exit code and `cleanup=verified`, writes the clean lease under the lock and
returns the original nonzero status. GitHub keeps the step and required check
red. W4 and W5 run after earlier failures when source cleanup succeeded and the
job has not been cancelled. The installed/model acceptance steps also retain
their independent failure scheduling. Evidence uploads run after failures.

The approval/storage collector shares the same process inspection helper.
Its explicit terminal libtest verdict still uses a separate workflow step.
Direct invocations of the lock wrapper retain strict failure behavior unless
the caller supplies `--verify-clean-failure`.

A signal, interruption, reserved timeout/launch status (124 or above), a killed
wrapper or uncertain cleanup leaves the lease dirty. The owned Homebrew cleanup
step retains its strict `--cleanup` mode, which cannot clear a preexisting dirty
lease. A signal arriving after reap during the clean-record write can still
leave a clean marker, as with the prior successful-step path.
Later locked steps fail rather than assume detached work has stopped. After
checking that no CI work or descendants remain on that host, an operator must
reset the marker while holding the same exclusive file lock. Do not delete or
replace the lock file while jobs may be running. Older branches or unrelated
workflows that do not use this lock are not coordinated by it.

W4 and W5 uploads fail if evidence is absent. Their artifacts include the
checked-out SHA, pull-request head SHA, and checked-out tree SHA. Linux PR
checkouts can be GitHub's synthetic merge commit; the Mac lanes use the exact
PR head. Compare these identities and the logs
before attributing evidence to a submitted head.

The goal is to reduce execution time, not to skip checks. Ten minutes is a
target rather than a guaranteed deadline: cold native builds, runner capacity,
queue times, model loading, and artifact uploads can exceed it. Measure the
complete run and each shard on the candidate before claiming a duration.

Normal MLX builds now exclude the optional `bindgen` build dependency. Bindgen's
proc-macro feature unification previously changed the build-script fingerprint
between Cargo package selections and caused repeated native CMake/Metal builds
inside one workflow. Checked-in bindings remain the normal build input;
`scripts/bindgen_check.sh` explicitly enables `regenerate-bindings` for the
pinned Linux regeneration gate. This removes that source of redundant work
without dropping verification or adding competing runners to the same Mac.
Complete candidate workflow timing is still required before claiming the
ten-minute target.

Mac checkout cleanup retains only the root `target/` Cargo build cache. Checkout
still selects the exact candidate, resets tracked files, and removes every other
untracked/ignored source path before qualification. Previous W4, W5, and Phase 1
evidence under `target/` is removed before any gate can upload artifacts.
Uploads from `target/` require successful cleanup, including when checkout or
the host lease fails; later gate failures still retain current-run evidence. A
regression test executes those
cleanup commands against stale tracked, ignored, untracked and nested-target
fixtures. This avoids deleting native build outputs between the two jobs and
between runs. Cargo's normal input/toolchain/dependency checks remain enabled;
no stale-binary or skip-build option is used. The Homebrew acceptance continues
to build a separate fresh installation and verify its candidate manifest, with
the original build tree made unavailable during installed testing. Cache misses
and toolchain/vendor changes still require rebuilds and can exceed the timing
target.

The Homebrew formula also retains a dedicated dependency cache under
`HOMEBREW_CACHE/alloy-cargo`, checks it with locked offline fetch first, and
fetches online only on a miss. Its native target directory stays inside the
fresh Homebrew build tree. This removes repeated registry downloads without
reusing compiled installation outputs. HTTP timeouts are per request; network
outages and empty caches are not covered by a guaranteed ten-minute bound.

The CI installation driver prepares locked Cargo dependencies with the pinned
toolchain before Homebrew invocation and records the cache state, commands,
Cargo version and lockfile digest. This is a fresh compiled installation with
prepared dependencies; its total includes preparation. Homebrew sandboxing,
fresh native compilation and installed acceptance remain unchanged.
