import contextlib
import importlib.util
import io
import json
from pathlib import Path
import plistlib
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "ci/runner_service.py"
spec = importlib.util.spec_from_file_location("runner_service", SCRIPT)
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)
LABEL = "actions.runner.example-alloy.Local-Mac"
ROW = f"123\t0\t{LABEL}\n"


class RunnerServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name).resolve()
        self.root = self.repo / ".local-runner"
        self.root.mkdir()
        self.settings = {
            "gitHubUrl": "https://github.com/example/alloy",
            "agentName": "Local-Mac",
            "workFolder": "_work",
        }
        self.save_settings()

    def save_settings(self):
        (self.root / ".runner").write_text(json.dumps(self.settings))

    def run_command(self, command, rows=("",), **kwargs):
        transitions = iter(rows)
        mutations = []
        def run(args, *, check, timeout, capture_output, text):
            self.assertTrue(check)
            self.assertGreater(timeout, 0)
            if args[1] == kwargs.get("timeout"):
                raise service.subprocess.TimeoutExpired(args, timeout)
            if args[1] == "list":
                stdout = next(transitions)
            elif args[1] == "print":
                plist = self.root / "launchagent.plist"
                source = kwargs.get("source", str(plist))
                if kwargs.get("external_once") and not mutations:
                    source = "/old/LaunchAgent.plist"
                revision = kwargs.get("revision")
                if kwargs.get("stale_once") and not mutations:
                    revision = "old"
                if revision is None:
                    revision = plistlib.loads(plist.read_bytes())[
                        "EnvironmentVariables"
                    ]["ALLOY_RUNNER_SERVICE_REVISION"]
                stdout = f"\tpath = {source}\n\tALLOY_RUNNER_SERVICE_REVISION => {revision}\n"
            else:
                mutations.append(args)
                if args[1] == kwargs.get("failure"):
                    raise service.subprocess.CalledProcessError(7, args)
                stdout = ""
            return service.subprocess.CompletedProcess(args, 0, stdout)

        with patch.object(service, "__file__", str(self.repo / "scripts/ci/runner_service.py")), \
             patch.object(service.sys, "argv", [str(SCRIPT), str(self.root), command]), \
             patch.object(service.subprocess, "run", side_effect=run), \
             patch.object(service.os, "kill", side_effect=kwargs.get("pid_error")), \
             patch.object(service.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            service.main()
        return output.getvalue(), mutations

    def test_install_keeps_service_configuration_and_logs_in_repo(self):
        output, calls = self.run_command("install")
        self.assertIn("Stopped", output)
        self.assertEqual(calls, [])
        plist = self.root / "launchagent.plist"
        config = plistlib.loads(plist.read_bytes())
        for key in ("WorkingDirectory", "StandardOutPath", "StandardErrorPath"):
            self.assertTrue(Path(config[key]).is_relative_to(self.root))
        self.assertTrue(config["KeepAlive"])
        path = config["EnvironmentVariables"]["PATH"]
        self.assertIn("/opt/homebrew/opt/rustup/bin", path.split(":"))
        self.assertEqual((self.root / ".path").read_text().strip(), path)
        self.assertEqual(config["ProgramArguments"], [str(self.root / "runsvc.sh")])
        self.assertEqual((self.root / ".service").read_text(), str(plist) + "\n")
        self.assertEqual(list(self.repo.iterdir()), [self.root])

    def test_start_bootstraps_repo_plist_and_existing_service_is_not_restarted(self):
        output, calls = self.run_command("start", rows=("", ROW))
        self.assertIn("Started", output)
        self.assertEqual(calls[0], [
            "launchctl", "bootstrap", f"gui/{service.os.getuid()}",
            str(self.root / "launchagent.plist"),
        ])
        _, calls = self.run_command("start", rows=(ROW, ROW))
        self.assertEqual(calls, [])

    def test_loaded_service_without_pid_is_kickstarted(self):
        self.run_command("install")
        _, calls = self.run_command("start", rows=(f"-\t0\t{LABEL}\n", ROW))
        self.assertEqual(calls[0], [
            "launchctl", "kickstart", f"gui/{service.os.getuid()}/{LABEL}",
        ])

    def test_stop_waits_for_launchd_removal_before_reporting_stopped(self):
        self.run_command("install")
        output, calls = self.run_command("stop", rows=(ROW, ROW, "", ""))
        self.assertIn("Stopped", output)
        self.assertEqual(calls[0], [
            "launchctl", "bootout", f"gui/{service.os.getuid()}/{LABEL}",
        ])

    def test_external_job_is_reported_and_replaced(self):
        external = {"source": "/old/LaunchAgent.plist", "revision": "old"}
        output, _ = self.run_command("status", rows=(ROW,), **external)
        self.assertIn("External service loaded", output)
        self.run_command("install")
        _, calls = self.run_command("start", rows=(ROW, "", ROW), external_once=True)
        self.assertEqual([call[1] for call in calls], ["bootout", "bootstrap"])

    def test_loaded_without_pid_is_reported_stopped(self):
        self.run_command("install")
        output, _ = self.run_command("status", rows=(f"-\t0\t{LABEL}\n",))
        self.assertIn("Loaded but stopped", output)
        self.assertNotIn("Started", output)

    def test_stale_repository_service_is_reloaded(self):
        self.run_command("install")
        _, calls = self.run_command("start", rows=(ROW, "", ROW), stale_once=True)
        self.assertEqual([call[1] for call in calls], ["bootout", "bootstrap"])

    def test_vanished_pid_is_not_reported_as_started(self):
        self.run_command("install")
        output, _ = self.run_command("status", rows=(ROW,), pid_error=ProcessLookupError)
        self.assertIn("Loaded but stopped", output)

    def test_status_reports_launchctl_list_timeout(self):
        with self.assertRaisesRegex(SystemExit, "launchctl list timed out"):
            self.run_command("status", timeout="list")

    def test_failed_mutations_and_timeouts_fail_command(self):
        self.run_command("install")
        for command, rows, operation in (
            ("start", ("", ROW), "bootstrap"),
            ("stop", (ROW, ""), "bootout"),
        ):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(SystemExit, rf"{operation} failed .*7"):
                    self.run_command(command, rows=rows, failure=operation)
                with self.assertRaisesRegex(SystemExit, rf"{operation} timed out"):
                    self.run_command(command, rows=rows, timeout=operation)

    def test_uninstall_preserves_runner_credentials_and_binaries(self):
        self.run_command("install")
        credentials = self.root / ".credentials"
        credentials.write_bytes(b"test fixture")
        self.run_command("uninstall", rows=("",))
        self.assertFalse((self.root / "launchagent.plist").exists())
        self.assertFalse((self.root / ".service").exists())
        self.assertEqual(credentials.read_bytes(), b"test fixture")
        self.assertTrue((self.root / ".runner").is_file())

    def test_workspace_escape_is_rejected_before_configuration_or_launch(self):
        for path in ("../outside", str(self.repo / "outside")):
            with self.subTest(path=path):
                self.settings["workFolder"] = path
                self.save_settings()
                with self.assertRaisesRegex(SystemExit, "workspace must remain inside"):
                    self.run_command("start", rows=())
                self.assertFalse((self.root / "launchagent.plist").exists())


if __name__ == "__main__":
    unittest.main()
