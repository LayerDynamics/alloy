"""Check interactive and redirected approval against an isolated real alloyd on macOS.

Build the CLI (npm run build in ts/cli) and the Metal-capable daemon
(cargo build --locked -p alloyd in the repository root). Run with Python 3.11+
and --artifact PATH pointing to the Qwen3-4B model directory.
"""

import argparse
import asyncio
import errno
import json
import os
import pathlib
import pty
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--artifact", type=pathlib.Path, required=True)
options = parser.parse_args()
cli = pathlib.Path(__file__).resolve().parents[1] / "bin/alloy.js"
artifact = options.artifact.resolve(strict=True)
if not artifact.is_dir():
    parser.error("--artifact must be a model directory")
repo = pathlib.Path(__file__).resolve().parents[3]
scratch = tempfile.TemporaryDirectory(prefix="alloy-approval-", dir="/tmp")
P = pathlib.Path(scratch.name)
# Only the artifact data link comes from the command line. The executable
# always points to the known build location in this checkout.
(P / "alloyd").symlink_to((repo / "target/debug/alloyd").resolve(strict=True))
(P / "model").symlink_to(artifact, target_is_directory=True)
scope = P / "scope"
scope.mkdir(exist_ok=True)
(scope / "sample").mkdir(exist_ok=True)
args = {"path": "sample", "max_entries": 4}
cfg = dict(
    read_root=str(scope),
    write_root=str(scope),
    shell_executables=["/bin/echo"],
    shell_cwd_roots=[str(scope)],
    http_destinations=[dict(origin="http://fixture.invalid/", address="127.0.0.1")],
    plugins=[],
    policy=dict(
        rules=[
            dict(
                tool_id="fs.list",
                allowed_arguments=[args],
                require_approval=True,
                timeout_ms=1000,
                max_output_bytes=4096,
            )
        ]
    ),
)
(P / "tools.json").write_text(json.dumps(cfg))


async def main(t):
    real = t + "/d"
    front = t + "/f"
    log = open(P / "daemon.log", "w")
    daemon = subprocess.Popen(
        [
            "./alloyd",
            "--metal",
            "--artifact",
            "./model",
            "--db",
            "./test.sqlite",
            "--socket",
            "./d",
            "--tools-config",
            "./tools.json",
            "--max-output-tokens",
            "512",
        ],
        cwd=P,
        shell=False,
        stdout=log,
        stderr=log,
    )
    try:
        for _ in range(1200):
            if daemon.poll() != None:
                raise RuntimeError((P / "daemon.log").read_text()[-1800:])
            if os.path.exists(real):
                break
            await asyncio.sleep(0.1)
        else:
            raise TimeoutError("Daemon did not create its socket")
        for redirected in [False, True]:
            records = []
            display = b""
            typed = False
            m, s = pty.openpty()
            os.set_blocking(m, False)

            async def proxy(r, w):
                nonlocal typed
                dr, dw = await asyncio.open_unix_connection(real)

                async def pump(src, dst, direction):
                    nonlocal typed
                    while line := await src.readline():
                        msg = json.loads(line)
                        records.append((direction, id(w), msg))
                        if (
                            redirected
                            and msg.get("params", {}).get("event")
                            == "approval_requested"
                            and not typed
                        ):
                            os.write(m, b"yes\n")
                            typed = True
                        dst.write(line)
                        await dst.drain()
                    dst.close()

                await asyncio.gather(
                    pump(r, dw, "cli"), pump(dr, w, "daemon"), return_exceptions=True
                )

            server = await asyncio.start_unix_server(proxy, front)
            err = open(P / "redirected.stderr", "wb") if redirected else None
            child = subprocess.Popen(
                [
                    "node",
                    str(cli),
                    "--socket",
                    front,
                    "-m",
                    'Call the fs.list tool exactly once with path "sample" and max_entries 4. Use the tool now. /no_think',
                ],
                stdin=s,
                stdout=s,
                stderr=err or s,
            )
            os.close(s)
            try:
                async with asyncio.timeout(150):
                    while True:
                        try:
                            display += os.read(m, 65536)
                        except BlockingIOError:
                            pass
                        except OSError as error:
                            if error.errno != errno.EIO:
                                raise
                        if not redirected and not typed and b"[yes/no]" in display:
                            os.write(m, b"yes\n")
                            typed = True
                        if child.poll() != None:
                            break
                        await asyncio.sleep(0.01)
            finally:
                if child.poll() == None:
                    child.kill()
                    child.wait()
                os.close(m)
                server.close()
                await server.wait_closed()
                if os.path.exists(front):
                    os.unlink(front)
                if err:
                    err.close()

            events = [
                x["params"]
                for d, connection, x in records
                if d == "daemon"
                and x.get("params", {}).get("event") == "approval_requested"
            ]
            controls = [
                (connection, x)
                for d, connection, x in records
                if d == "cli"
                and x.get("method") in ("session.pause", "session.approve")
            ]
            assert typed and len(events) == len(controls) == 1, (
                display[-800:],
                controls,
                len(events),
            )
            e = events[0]
            control_peer, c = controls[0]
            b = e["body"]
            assert (
                b["tool_id"] == "fs.list"
                and c["params"]["session_id"] == e["session_id"]
            )
            assert any(
                d == "daemon"
                and connection == control_peer
                and x.get("id") == c["id"]
                and "result" in x
                for d, connection, x in records
            )
            if redirected:
                assert (
                    c["method"] == "session.pause"
                    and b"[yes/no]" not in display
                    and child.returncode == 3
                )
            else:
                assert (
                    c["method"] == "session.approve"
                    and c["params"]["allow"] is True
                    and c["params"]["call_id"] == b["call_id"]
                    and ('tool_id="fs.list" call_id="' + b["call_id"] + '"').encode()
                    in display
                    and child.returncode == 0
                )
            print(
                redirected, b["tool_id"], b["call_id"], c, child.returncode, flush=True
            )
    finally:
        daemon.terminate()
        daemon.wait(timeout=15)


with scratch:
    asyncio.run(main(str(P)))
