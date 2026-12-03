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
        with patch.object(service, "__file__", str(self.repo / "scripts/ci/runner_service.py")), \
             patch.object(service.sys, "argv", [str(SCRIPT), str(self.root), command]), \
             patch.object(service.subprocess, "check_output", side_effect=rows), \
             patch.object(service.subprocess, "run") as launch, \
             patch.object(service.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            service.main()
        return output.getvalue(), launch.call_args_list

    def test_install_keeps_service_configuration_and_logs_in_repo(self):
        output, calls = self.run_command("install")
        self.assertIn("Stopped", output)
        self.assertEqual(calls, [])
        plist = self.root / "launchagent.plist"
        config = plistlib.loads(plist.read_bytes())
        for key in ("WorkingDirectory", "StandardOutPath", "StandardErrorPath"):
            self.assertTrue(Path(config[key]).is_relative_to(self.root))
        self.assertEqual(config["ProgramArguments"], [str(self.root / "runsvc.sh")])
        self.assertEqual((self.root / ".service").read_text(), str(plist) + "\n")
        self.assertEqual(list(self.repo.iterdir()), [self.root])

    def test_start_bootstraps_repo_plist_and_existing_service_is_not_restarted(self):
        output, calls = self.run_command("start", rows=("", ROW))
        self.assertIn("Started", output)
        self.assertEqual(calls[0].args[0], [
            "launchctl", "bootstrap", f"gui/{service.os.getuid()}",
            str(self.root / "launchagent.plist"),
        ])
        _, calls = self.run_command("start", rows=(ROW, ROW))
        self.assertEqual(calls, [])

    def test_loaded_service_without_pid_is_kickstarted(self):
        _, calls = self.run_command("start", rows=(f"-\t0\t{LABEL}\n", ROW))
        self.assertEqual(calls[0].args[0], [
            "launchctl", "kickstart", f"gui/{service.os.getuid()}/{LABEL}",
        ])

    def test_stop_waits_for_launchd_removal_before_reporting_stopped(self):
        self.run_command("install")
        output, calls = self.run_command("stop", rows=(ROW, ROW, "", ""))
        self.assertIn("Stopped", output)
        self.assertEqual(calls[0].args[0], [
            "launchctl", "bootout", f"gui/{service.os.getuid()}/{LABEL}",
        ])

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
