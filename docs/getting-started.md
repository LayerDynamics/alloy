# Getting started

Alloy runs local model inference and an agent loop on Apple Silicon. You use
`alloy start` to prepare a model and run the daemon, then connect with
`alloy chat` or `alloy monitor` from another terminal.

## Install

You need an Apple Silicon Mac, macOS 14 or newer, Homebrew, and Xcode 15 or
newer with the command-line and Metal compiler tools.

```bash
brew tap LayerDynamics/alloy
brew trust --formula layerdynamics/alloy/alloy
brew install LayerDynamics/alloy/alloy
alloy --version
```

The tap installs a preview built from a pinned source commit. The first build
can take several minutes. Homebrew manages the CLI's private Node runtime;
you do not need to change your shell's Node version. Installation does not
start Alloy or download a model.

For the latest repository source, use the [contributor setup](../README.md#contributor-checkout).

## Choose a model

Run guided setup and start the daemon:

```bash
alloy start
```

Guided setup uses the pinned `mlx-community/Qwen3-4B-4bit` model. When prompted,
enter an existing model directory, choose `download`, or choose `cancel`.
Alloy checks the model's files and hashes before saving its settings.

You can also configure the model separately:

```bash
alloy setup --artifact /path/to/qwen3-4b-4bit
```

Or explicitly download it:

```bash
alloy setup --download
```

`setup` saves settings and exits. Run `alloy start` afterward. Existing model
directories are never overwritten. Downloads use the pinned model revision
and verify each file before making it available.

For scripts, provide a valid local model or an explicit `--download` option.
Noninteractive commands do not wait for a setup prompt.

## Start a conversation

Leave `alloy start` running and wait for **`READY — Alloy API 1`**. In a second
terminal:

```bash
alloy chat
```

To send one message and exit:

```bash
alloy -m "Explain what a KV cache does."
```

Chat streams text as the model generates it. The first response can take
longer while the model loads. Progress and warnings appear on stderr; model
text appears on stdout.

To reconnect to a saved session, run `alloy chat --resume SESSION_ID`.
The CLI reads its history and continues using that session. An explicitly
paused session must be reactivated separately through the API.

Ctrl+C in the `start` terminal stops the daemon it owns. If Alloy reused an
existing compatible daemon, that daemon keeps running. Start one daemon per
socket and wait for its ready message before connecting clients.

## Monitor the system

```bash
alloy monitor
```

The monitor shows host activity even when the daemon is offline. It does not
start a daemon or download a model. See the [monitor guide](monitor.md) for
options and measurement details.

## Settings and data

Settings and default session, socket and cache paths use `~/.alloy/`. Set
`ALLOY_CONFIG_DIR` to choose another configuration directory, and use the same
value in each terminal. Model files can live elsewhere; setup records their
location.

The CLI communicates with the daemon through a local Unix socket. Current
source builds also support optional tool access configured at startup; see
[Tool configuration](tools/configuration.md) for the required build and setup.

## If something goes wrong

Run:

```bash
alloy doctor
```

`doctor` checks configuration, local model metadata and daemon readiness. It
reports what needs attention without downloading a model, starting a daemon
or changing settings. Add `--json` for structured output.

| Problem | What to check |
| --- | --- |
| Setup asks for a model | Choose a complete Qwen3-4B-4bit directory or explicitly choose download. |
| Chat cannot connect | Keep `alloy start` open, wait for `READY`, and check that both terminals use the same configuration directory and socket. |
| The first response is taking time | Watch chat's stderr progress messages and the monitor's model-residency panel. |
| Native libraries or Metal are unavailable | Run `alloyd --check-native` and check the Xcode and Metal toolchain used for installation. |
| Tool policy changes are not applied | Stop and restart the daemon with the intended `--tools-config` path. |

`READY` confirms that the daemon's API is listening. `alloyd --check-native`
checks CPU and Metal without a model. A successful chat response confirms
that the selected model can generate text.

## Upgrade

```bash
brew update
brew upgrade LayerDynamics/alloy/alloy
```

Stop the old foreground daemon, then run `alloy start` again. Settings, models,
sessions and cache data are kept outside Homebrew's Cellar. A compatible
running daemon is reused until you stop it.
