#!/usr/bin/env python3
"""Manage the repo-owned macOS Actions service without LaunchAgents files."""
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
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

    def service_row():
        output = subprocess.check_output(["launchctl", "list"], text=True)
        for row in output.splitlines():
            columns = row.split()
            if len(columns) == 3 and columns[2] == label:
                return row
        return None

    def status():
        print(f"status {label}:")
        if not plist.is_file():
            print("not installed")
            return
        print(plist)
        row = service_row()
        print(f"Started:\n{row}" if row else "Stopped")

    def install():
        logs = root / "service-logs"
        logs.mkdir(exist_ok=True)
        configuration = {
            "Label": label,
            "ProgramArguments": [str(root / "runsvc.sh")],
            "WorkingDirectory": str(root),
            "StandardOutPath": str(logs / "stdout.log"),
            "StandardErrorPath": str(logs / "stderr.log"),
            "EnvironmentVariables": {"ACTIONS_RUNNER_SVC": "1"},
            "RunAtLoad": True,
            "SessionCreate": True,
            "ProcessType": "Interactive",
        }
        # Replace only repo-owned files; no ~/Library or global wrapper writes.
        pending = root / "launchagent.plist.pending"
        pending.write_bytes(plistlib.dumps(configuration))
        pending.replace(plist)
        service.write_text(str(plist) + "\n")

    if command == "status":
        status()
    elif command == "install":
        install()
        status()
    elif command == "start":
        install()
        row = service_row()
        if row is None:
            subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
        elif row.split()[0] == "-":
            subprocess.run(["launchctl", "kickstart", target], check=True)
        status()
    else:
        if service_row() is not None:
            subprocess.run(["launchctl", "bootout", target], check=True)
            deadline = time.monotonic() + 15
            while service_row() is not None:
                if time.monotonic() >= deadline:
                    raise SystemExit("Runner service has not stopped; refusing restart")
                time.sleep(0.1)
        if command == "uninstall":
            plist.unlink(missing_ok=True)
            service.unlink(missing_ok=True)
        status()


if __name__ == "__main__":
    main()
