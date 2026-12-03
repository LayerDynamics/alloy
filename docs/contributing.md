# Contributor setup

Run these commands from the repository root.

Install Node `26.13.0`, the [pinned Rust toolchain](../rust-toolchain.toml),
CMake 3.16 or newer, a C++20 compiler and the native Mac Metal build tools.
From the repository root:

```bash
npm --prefix ts/cli ci
npm --prefix ts/cli run build
node ts/cli/bin/alloy.js start
```

Use `node ts/cli/bin/alloy.js` in place of `alloy` for the commands above.
The source launcher builds the checkout's daemon with Cargo. The first build
compiles vendored MLX; later builds are incremental. To use a prebuilt daemon,
pass `--alloyd-bin /absolute/path/to/alloyd`. `CARGO_TARGET_DIR` can select a
separate build directory.

### Local pre-push checks

Rust directory modules use `module/mod.rs` throughout the crate source trees.
Keep child declarations in that file; leaf modules remain `child.rs`. When
moving a module, update relative includes and evidence-collector source paths.

Enable the repository's tracked hook once per checkout:

```bash
git config --local core.hooksPath scripts/hooks
```

On macOS, each push first checks the registered GitHub Actions runner through
the repository-owned `scripts/ci/runner-service.sh` command. The canonical
installation is `.local-runner/` inside this checkout, including credentials,
the disposable `_work` checkout, build caches and service logs. This directory
is ignored by Git; do not create a runner installation outside the repository.

The runner must already be downloaded and registered in `.local-runner/`, with
its `.runner` configuration and `runsvc.sh` present. The service command manages
that existing registration; it does not download or register a new runner.
From the repository root, inspect or start it with:

```bash
scripts/ci/runner-service.sh status
scripts/ci/runner-service.sh start
```

The hook installs missing service configuration, starts a stopped service and
requires a live process before continuing. A running runner is left available
for its current job. Service configuration is written and loaded directly from
`.local-runner/launchagent.plist`, with no global wrapper or external
LaunchAgents entry. After login, run the `start` command above or let pre-push
start the service. See [parallel CI verification](ci-parallel-verification.md)
for the runner layout and execution requirements.

The hook then checks `docker info`, opens Docker Desktop if needed, and waits
for the daemon before running the existing native MLX, Qwen3, engine, harness,
and daemon checks. A startup or test failure blocks the push. Docker startup
does not move the native Mac CPU/GPU tests into containers.

The default startup polling window is 120 seconds per service; Docker API
probes are individually limited to five seconds. Override the polling window
with `ALLOY_PRE_PUSH_START_TIMEOUT_SECONDS` or the service command's absolute
path with `ALLOY_RUNNER_COMMAND`. Runner process readiness is a local check;
GitHub connectivity is still reported by the runner and Actions UI.

Run the same checks without pushing:

```bash
bash scripts/hooks/pre-push </dev/null
```

### Report pull request checks

Use the repository's Actions status check before reporting CI on a PR. Pass
the run ID for **each** required workflow; it reads the PR head, the exact run
attempt, every job conclusion and the first failed step. A completed failed job
is reported immediately even when another job keeps the workflow in progress.

```bash
python3 -B scripts/ci/actions_status.py --pr 120 \
  --run 47097664750 --run 47097664776
```

The command prints JSON and exits 0 only when every supplied run succeeded on
the current PR head. Exit 1 means a failed job or stale head; 2 means status
could not be established; 3 means a run is still in progress or has another
non-success conclusion. To inspect a
historical attempt, add `--attempt RUN_ID:ATTEMPT`; never describe the latest
attempt's workflow conclusion as the earlier attempt's result.
