# Configure tools and approvals

This guide describes the current source build. The Homebrew preview pinned to
`31e7a69` does not include `--tools-config`; follow the
[contributor setup](../../README.md#contributor-checkout) to use these features.

Tool configuration controls which files, commands and HTTP destinations the
agent can access. The daemon reads a local JSON file at startup:

```bash
alloy start --tools-config /absolute/path/to/tools.json
```

For a native daemon launch, pass the same `--tools-config` option to `alloyd`
alongside `--artifact`. If a daemon is already running, restart it with the new
configuration. The CLI reports this requirement instead of reusing a daemon
with a different policy.

The model cannot supply this configuration or change it through an approval
request. Policy evaluation stays in the daemon.

## Example configuration

Replace the absolute paths with resources you want to make available. This
example permits only the exact `fs.read` request in `allowed_arguments`.
The other registered tools have no matching policy rule and remain denied,
including shell and HTTP access.

```json
{
  "read_root": "/absolute/workspace",
  "write_root": "/absolute/workspace",
  "shell_executables": ["/bin/echo"],
  "shell_cwd_roots": ["/absolute/workspace"],
  "http_destinations": [
    {"origin": "http://fixture.invalid/", "address": "127.0.0.1"}
  ],
  "policy": {
    "rules": [
      {
        "tool_id": "fs.read",
        "allowed_arguments": [{"path": "fixture.txt", "offset": 0, "length": 4096}],
        "require_approval": false,
        "timeout_ms": 1000,
        "max_output_bytes": 65536
      }
    ]
  },
  "plugins": []
}
```

The file is limited to 1 MiB. The loader rejects duplicate keys, unknown
fields, excessive nesting, invalid policy, missing scopes and policy rules
for unregistered tools.

Filesystem tools use explicit roots. Shell tools use allowed executable paths
and working directories. HTTP tools use a configured origin and IP address;
the daemon does not fill in a missing destination through ambient DNS.
Executable aliases follow the builtins' canonical-path checks.

## Approvals

When a tool needs approval, the CLI displays the daemon's exact invocation and
asks for yes or no. EOF, Ctrl+C and noninteractive input cancel the request;
they do not approve it. The CLI sends the decision to the daemon over a
separate socket while the original request waits.

Tool data is quoted, bounded for display and written to stderr. Assistant text
stays on stdout. Approving a request does not change the policy or grant access
to a different command, path or destination.

## Local plugins

Add plugin objects to `plugins` in the order they should load. Each object
specifies `id`, `version`, an absolute `program`, `args`, an absolute `cwd` and
`sandbox`.

The available sandbox modes are:

- `{"mode":"trusted"}` — run within the trusted plugin boundary.
- `{"mode":"mac_os","read_files":[],"read_trees":[],"write_trees":[]}` —
  declare the resources available to the macOS sandbox.

Restricted execution fails if the platform cannot provide it. All plugin
handshakes must succeed before the configured runtime becomes available.
See the [plugin protocol](../plugins/tool-hooks-v1.md) and
[macOS process ownership](../plugins/macos-broker-recovery.md) for details.

## Turn and output limits

| Limit | Default |
| --- | --- |
| Generation rounds | 8 per turn |
| Tool calls | 32 per turn |
| Turn duration | 120 seconds |
| Inline output | 8 KiB |
| Collected output | At most 1 MiB per builtin |
| Complete notification | 2 MiB |
| Socket write timeout | 5 seconds |

Registry and policy limits can reduce output sizes and execution time.
Explicit paired RPC transport options override the notification and socket
write defaults. Oversized notifications are rejected before any partial
frame is written.

These limits do not increase the model's context capacity. Before executing a
batch, the daemon checks whether its bounded results can fit the selected
profile. It can lower the inline threshold and store larger complete results
as artifacts. If the results still cannot fit, or the tokenizer has no
verified projection bound, it rejects the batch before recording a tool intent
or performing an effect. The current native projection bound supports the
pinned Qwen3-4B corpus tokenizer.

When a turn expires, the daemon cancels that turn's operation. Cancellation
during an HTTP exchange follows the builtin's bounded synchronous exchange
behavior.

## Stored results and resumed sessions

Artifacts are stored beside the session database, using its path with the
extension replaced by `artifacts`. Full results remain in durable storage.
Model-facing JSON escapes angle brackets; history contains opaque artifact
references. Rendering a reference does not open the file, grant access or turn
tool text into instructions.

Large errors also remain intact in session history. If an error's serialized
content exceeds 256 bytes, the model receives a marked preview explaining
where the full result is retained. The `sessions.resume` RPC returns the
original events; the preview does not replace them.

After restart, the daemon recovers saved tool intent state without
reexecuting an effect automatically. Message-attached artifact references are
quoted data and do not grant file access. Tool-session reconstruction projects
saved skill instructions and compaction checkpoints from durable history.
Model-change events are currently rejected because their reconstruction path
is not implemented.
