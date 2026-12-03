# System monitor

Open a separate terminal while `alloy start` is running:

```bash
alloy monitor
```

The monitor has a colored, responsive TUI with separate system, accelerator
and Alloy runtime panels. Usage bars and up to 60 recent samples show CPU,
GPU, unified RAM and reservation trends; the larger view also graphs ANE
power. Admission pauses, emergency pressure and cancellation awaiting cleanup
have explicit labels. A wider terminal (around 120 columns) places system and
hardware panels side by side; an 80×24 terminal keeps the core readings visible.
`NO_COLOR=1` disables color. Small terminals retain usage bars and history in
a compact view; very short windows prioritize pressure, pending cleanup and
source freshness. Full panels need at least 60 columns and 22 terminal rows.
`TERM=dumb` prints one plain snapshot.

On Apple Silicon, the default monitor reads GPU utilization, CPU/GPU/ANE
power estimates, frequency states and thermal pressure as the current user.
All hardware sampling is unprivileged and enabled by default. Homebrew
installs the native sampler with the CLI; a contributor build compiles it
with Xcode Command Line Tools. Monitoring never builds or installs a helper
at runtime. GPU utilization and native power samples keep independent status
and timestamps.

The runtime panel shows the live admission budget, reserved memory, pressure,
request and cached model-residency metadata. The monitor stays usable when
`alloyd` is unavailable and shows the next setup/start or connection-repair
step. It periodically reloads saved configuration while disconnected, so it
can follow setup in another terminal; an explicit `--socket` remains fixed.
An older daemon without `daemon.metrics` must be stopped and restarted with
the current build. Monitoring itself never starts a daemon or downloads a model.

The monitor never invokes `sudo` or Apple's `powermetrics` command, installs
a privileged service, or requests authorization. The old `--powermetrics`
flag remains a compatibility alias for the same default native collector.
ANE power is an estimated component reading in watts/milliwatts. It does not
measure ANE utilization or show that Alloy is running on the ANE. Frequency
readings are averages of reported frequency states; they are not a direct
measurement of throttled hardware clocks. Unsupported counters remain
explicitly unavailable with their source diagnostics.

Press `q` or Ctrl+C to exit. Use `--interval 2000` for a two-second refresh
or `--socket /path/to/alloyd.sock` for another daemon socket. Capture one
snapshot, or record a stream of JSON snapshots for comparison:

```bash
alloy monitor --once --json
alloy monitor --json > /tmp/alloy-monitor.ndjson
```

Missing measurements are `null`, distinct from zero; stale readings carry
their age and errors. CPU/GPU share one physical memory capacity. Non-free
system RAM includes reclaimable pages and is not an app-memory total.
The monitor keeps these samples local. See
[monitor design reference](designs/live-monitor.md) for measurement sources
and units.
