#!/usr/bin/env python3
"""Manage the repo-owned macOS Actions service without LaunchAgents files."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in (
        "install", "start", "stop", "status", "uninstall"
    ):
        raise SystemExit("usage: runner-service.sh install|start|stop|status|uninstall")
    root = Path(sys.argv[1])
    if root.is_symlink() or root.resolve().parent != Path(__file__).resolve().parents[2]:
        raise SystemExit("Runner must be a directory inside this repository")
    settings = json.loads((root / ".runner").read_text(encoding="utf-8-sig"))
    workspace = root / settings["workFolder"]
    if not workspace.resolve().is_relative_to(root.resolve()):
        raise SystemExit("Runner workspace must remain inside the runner directory")
    repository = urlsplit(settings["gitHubUrl"]).path.strip("/").replace("/", "-")
    label = f"actions.runner.{repository}.{settings['agentName']}".replace(" ", "_")
    plist = root / "launchagent.plist"
    service = root / ".service"
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{label}"
    command = sys.argv[2]

    toolchain = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo") / "bin"
    path = ":".join(map(str, (
        toolchain, Path.home() / ".cargo/bin", Path.home() / ".local/bin",
        Path.home() / ".docker/bin", "/opt/homebrew/bin", "/usr/local/bin",
        "/opt/homebrew/opt/rustup/bin", "/usr/local/opt/rustup/bin",
        "/Applications/Docker.app/Contents/Resources/bin", "/usr/bin", "/bin",
        "/usr/sbin", "/sbin",
    )))
    logs = root / "service-logs"
    configuration = {
        "Label": label,
        "ProgramArguments": [str(root / "runsvc.sh")],
        "WorkingDirectory": str(root),
        "StandardOutPath": str(logs / "stdout.log"),
        "StandardErrorPath": str(logs / "stderr.log"),
        "EnvironmentVariables": {"ACTIONS_RUNNER_SVC": "1", "PATH": path},
        "RunAtLoad": True,
        "KeepAlive": True,
        "SessionCreate": True,
        "ProcessType": "Interactive",
    }
    revision = hashlib.sha256(plistlib.dumps(configuration)).hexdigest()
    configuration["EnvironmentVariables"]["ALLOY_RUNNER_SERVICE_REVISION"] = revision

    def launchctl(*args, capture=False):
        return subprocess.run(
            ["launchctl", *args], check=True, timeout=5,
            capture_output=capture, text=True,
        ).stdout

    def loaded():
        # Use list for existence so a failed print cannot masquerade as absence.
        for row in launchctl("list", capture=True).splitlines():
            columns = row.split()
            if len(columns) == 3 and columns[2] == label:
                details = launchctl("print", target, capture=True)
                source = re.search(r"^\tpath = (.+)$", details, re.MULTILINE)
                owned = bool(source and source[1] == str(plist))
                current = owned and bool(re.search(
                    rf"^\s*ALLOY_RUNNER_SERVICE_REVISION => {revision}$",
                    details, re.MULTILINE,
                ))
                pid = columns[0]
                if pid.isdecimal() and int(pid) > 0:
                    try:
                        os.kill(int(pid), 0)
                    except ProcessLookupError:
                        pid = "-"
                return row, owned, current, pid.isdecimal() and int(pid) > 0
        return None

    def status(job):
        print(f"status {label}:")
        if job and not job[1]:
            print("External service loaded")
        elif job and job[3]:
            print(f"Started:\n{job[0]}")
        elif job:
            print("Loaded but stopped")
        elif plist.is_file():
            print("Stopped")
        else:
            print("not installed")

    def replace_file(destination, contents):
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as pending:
            temporary = Path(pending.name)
            try:
                pending.write(contents)
                pending.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)

    def install():
        if logs.is_symlink():
            raise SystemExit("Runner service logs must remain inside the repository")
        logs.mkdir(exist_ok=True)
        # The vendor runsvc.sh replaces PATH with .path when present.
        replace_file(root / ".path", (path + "\n").encode())
        replace_file(plist, plistlib.dumps(configuration))
        replace_file(service, (str(plist) + "\n").encode())

    def wait_for(predicate, message):
        deadline = time.monotonic() + 15
        while True:
            job = loaded()
            if predicate(job):
                return job
            if time.monotonic() >= deadline:
                raise SystemExit(message)
            time.sleep(0.1)

    def stop():
        launchctl("bootout", target)
        wait_for(lambda job: job is None, "Runner service has not stopped")

    try:
        with (root / ".service.lock").open("a") as lock:
            deadline = time.monotonic() + 60
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise SystemExit("Timed out waiting for the runner service lock")
                    time.sleep(0.1)
            job = loaded()
            if command == "install":
                install()
            elif command == "start":
                install()
                if job and not job[2]:
                    stop()
                    job = None
                if job is None:
                    launchctl("bootstrap", domain, str(plist))
                elif not job[3]:
                    launchctl("kickstart", target)
                if job is None or not job[3]:
                    job = wait_for(
                        lambda job: bool(job and job[2] and job[3]),
                        "Runner service did not start with a live PID",
                    )
            elif command in ("stop", "uninstall"):
                if job:
                    stop()
                    job = None
                if command == "uninstall":
                    plist.unlink(missing_ok=True)
                    service.unlink(missing_ok=True)
            status(job)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"launchctl {exc.cmd[1]} timed out after {exc.timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"launchctl {exc.cmd[1]} failed (exit {exc.returncode})") from exc


if __name__ == "__main__":
    main()
