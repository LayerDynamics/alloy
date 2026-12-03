import os
import errno
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "ci/mac_locked_step.py"


class MacCiLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.env = os.environ.copy()
        self.env.pop("GITHUB_ACTIONS", None)
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.env["ALLOY_CI_LOCK_TEST_PATH"] = str(self.root / "host.lock")

    def launch(self, code, *, verify_failure=False):
        return subprocess.Popen(
            [sys.executable, str(SCRIPT), *(["--verify-clean-failure"] if verify_failure else []), "--", sys.executable, "-c", code],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

    def test_steps_on_same_host_do_not_overlap(self):
        events = self.root / "events"
        code = (
            "import sys,time\n"
            f"p={str(events)!r}\n"
            "with open(p,'a') as f: f.write(sys.argv[1]+' start\\n')\n"
            "time.sleep(.25)\n"
            "with open(p,'a') as f: f.write(sys.argv[1]+' end\\n')\n"
        )
        first = self.launch(code.replace("sys.argv[1]", repr("first")))
        second = self.launch(code.replace("sys.argv[1]", repr("second")))
        for child in (first, second):
            _, err = child.communicate(timeout=10)
            self.assertEqual(child.returncode, 0, err)
        lines = events.read_text().splitlines()
        self.assertIn(lines, [["first start", "first end", "second start", "second end"],
                              ["second start", "second end", "first start", "first end"]])

    def test_cancelled_waiter_does_not_run_and_symlink_is_rejected(self):
        ready = self.root / "ready"
        marker = self.root / "unexpected"
        holder = self.launch(f"import pathlib,time; pathlib.Path({str(ready)!r}).touch(); time.sleep(1)")
        self.addCleanup(lambda: holder.poll() is None and holder.kill())
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(ready.exists())
        waiter = self.launch(f"import pathlib; pathlib.Path({str(marker)!r}).touch()")
        time.sleep(.15)
        waiter.send_signal(signal.SIGTERM)
        _, err = waiter.communicate(timeout=5)
        self.assertEqual(waiter.returncode, 128 + signal.SIGTERM, err)
        self.assertFalse(marker.exists())
        holder.communicate(timeout=5)
        self.assertEqual(holder.returncode, 0)
        os.unlink(self.env["ALLOY_CI_LOCK_TEST_PATH"])
        os.symlink(str(self.root / "target"), self.env["ALLOY_CI_LOCK_TEST_PATH"])
        rejected = subprocess.run(
            [sys.executable, str(SCRIPT), "--", sys.executable, "-c", "pass"],
            env=self.env, capture_output=True, text=True, timeout=5,
        )
        self.assertNotEqual(rejected.returncode, 0)
        self.assertFalse((self.root / "target").exists())

    def test_cancelled_holder_keeps_lock_until_child_finishes_cleanup(self):
        ready, cleaned = self.root / "ready", self.root / "cleaned"
        code = (
            "import pathlib,signal,sys,time\n"
            "def stop(*_):\n"
            f" time.sleep(.3); pathlib.Path({str(cleaned)!r}).touch(); sys.exit(0)\n"
            "signal.signal(signal.SIGTERM,stop)\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            "while True: time.sleep(.05)\n"
        )
        holder = self.launch(code)
        self.addCleanup(lambda: holder.poll() is None and holder.kill())
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(ready.exists())
        holder.send_signal(signal.SIGTERM)
        waiter = self.launch(f"import pathlib,sys; sys.exit(0 if pathlib.Path({str(cleaned)!r}).exists() else 7)")
        _, err = waiter.communicate(timeout=5)
        self.assertNotEqual(waiter.returncode, 0)
        self.assertIn("lease ended unexpectedly", err)
        _, err = holder.communicate(timeout=5)
        self.assertEqual(holder.returncode, 128 + signal.SIGTERM, err)
        self.assertTrue(cleaned.exists(), "waiter acquired the lock before child cleanup")

    def test_killed_wrapper_does_not_release_live_step_lock(self):
        ready, done = self.root / "ready", self.root / "done"
        holder = self.launch(
            f"import pathlib,time; pathlib.Path({str(ready)!r}).touch(); time.sleep(.5); pathlib.Path({str(done)!r}).touch()"
        )
        self.addCleanup(lambda: holder.poll() is None and holder.kill())
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(ready.exists())
        holder.kill()
        waiter = self.launch(f"import pathlib,sys; sys.exit(0 if pathlib.Path({str(done)!r}).exists() else 7)")
        _, err = waiter.communicate(timeout=5)
        self.assertNotEqual(waiter.returncode, 0)
        self.assertIn("lease ended unexpectedly", err)
        self.assertTrue(done.exists())
        holder.communicate(timeout=5)
        self.assertEqual(holder.returncode, -signal.SIGKILL)

    def test_dirty_lease_blocks_after_detached_child_closes_descriptors(self):
        ready, done = self.root / "ready", self.root / "done"
        grandchild = f"import pathlib,time; time.sleep(1); pathlib.Path({str(done)!r}).touch()"
        parent = (
            "import pathlib,subprocess,sys,time\n"
            f"subprocess.Popen([sys.executable,'-c',{grandchild!r}], start_new_session=True, "
            "close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            "time.sleep(.25)\n"
        )
        holder = self.launch(parent)
        self.addCleanup(lambda: holder.poll() is None and holder.kill())
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(ready.exists())
        holder.kill()
        waiter = self.launch("raise SystemExit(0)")
        _, err = waiter.communicate(timeout=5)
        self.assertNotEqual(waiter.returncode, 0)
        self.assertIn("lease ended unexpectedly", err)
        self.assertFalse(done.exists(), "test did not observe the still-running detached child")
        holder.communicate(timeout=5)
        while not done.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue(done.exists(), "detached fixture did not finish")

    def test_failed_step_leaves_dirty_and_cleanup_cannot_clear_it(self):
        failed = self.launch("raise SystemExit(7)")
        failed.communicate(timeout=5)
        self.assertEqual(failed.returncode, 7)
        marker = self.root / "cleanup"
        cleanup = subprocess.run(
            [sys.executable, str(SCRIPT), "--cleanup", "--", sys.executable, "-c",
             f"import pathlib; pathlib.Path({str(marker)!r}).touch()"],
            env=self.env, capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(cleanup.returncode, 0, cleanup.stderr)
        self.assertTrue(marker.exists())
        refused = self.launch("raise SystemExit(0)")
        _, err = refused.communicate(timeout=5)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("lease ended unexpectedly", err)

    def test_verified_assertion_failure_stays_red_and_next_step_runs(self):
        failed = self.launch("assert False, 'intentional acceptance failure'", verify_failure=True)
        out, err = failed.communicate(timeout=10)
        self.assertEqual(failed.returncode, 1, err)
        self.assertIn("intentional acceptance failure", err)
        self.assertIn("exit_code=1 cleanup=verified", out)
        self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"clean\n")
        next_step = self.launch("pass")
        _, err = next_step.communicate(timeout=5)
        self.assertEqual(next_step.returncode, 0, err)

    def test_verified_failure_keeps_shell_pipefail_and_cargo_status(self):
        for status in (7, 101):
            with self.subTest(status=status):
                script = self.root / "acceptance.sh"
                script.write_text(f"exit {status} | cat\n")
                failed = subprocess.run(
                    [sys.executable, str(SCRIPT), "--verify-clean-failure", str(script)],
                    env=self.env, capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(failed.returncode, status, failed.stderr)
                self.assertIn("cleanup=verified", failed.stdout)
                next_step = self.launch("pass")
                _, err = next_step.communicate(timeout=5)
                self.assertEqual(next_step.returncode, 0, err)

    def test_verified_failure_refuses_detached_survivor(self):
        pidfile = self.root / "detached.pid"
        code = (
            "import os,pathlib,subprocess\n"
            "child=subprocess.Popen(['/bin/sleep','30'], start_new_session=True, "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
            "env={}, close_fds=True)\n"
            f"pathlib.Path({str(pidfile)!r}).write_text(str(child.pid))\n"
            "os._exit(1)\n"
        )
        failed = self.launch(code, verify_failure=True)
        try:
            out, err = failed.communicate(timeout=10)
            self.assertEqual(failed.returncode, 1, err)
            self.assertIn("cleanup=unverified", out)
            self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"dirty\n")
            next_step = self.launch("pass")
            _, err = next_step.communicate(timeout=5)
            self.assertNotEqual(next_step.returncode, 0)
            self.assertIn("lease ended unexpectedly", err)
        finally:
            if pidfile.exists():
                try:
                    os.kill(int(pidfile.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_verified_mode_retains_signal_and_timeout_dirty_state(self):
        for code, status in [
            ("import os,signal; os.kill(os.getpid(),signal.SIGTERM)", 143),
            ("raise SystemExit(124)", 124),
            ("raise SystemExit(137)", 137),
        ]:
            with self.subTest(status=status):
                self.env["ALLOY_CI_LOCK_TEST_PATH"] = str(self.root / f"lock-{status}")
                failed = self.launch(code, verify_failure=True)
                out, err = failed.communicate(timeout=10)
                self.assertEqual(failed.returncode, status, err)
                self.assertNotIn("cleanup=verified", out)
                self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"dirty\n")

    def test_verified_cleanup_cannot_clear_preexisting_dirty_lease(self):
        failed = self.launch("raise SystemExit(7)")
        failed.communicate(timeout=5)
        cleanup = subprocess.run(
            [sys.executable, str(SCRIPT), "--cleanup", "--verify-clean-failure", "--",
             sys.executable, "-c", "raise SystemExit(1)"],
            env=self.env, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(cleanup.returncode, 1, cleanup.stderr)
        self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"dirty\n")

    def test_verified_mode_interrupted_wrapper_keeps_dirty_after_child_exits_zero(self):
        ready = self.root / "ready"
        code = (
            "import pathlib,signal,sys,time\n"
            "signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            "while True: time.sleep(.01)\n"
        )
        holder = self.launch(code, verify_failure=True)
        self.addCleanup(lambda: holder.poll() is None and holder.kill())
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(ready.exists())
        holder.send_signal(signal.SIGTERM)
        _, err = holder.communicate(timeout=5)
        self.assertEqual(holder.returncode, 143, err)
        self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"dirty\n")

    def test_failed_process_inspection_keeps_dirty_lease(self):
        marker = self.root / "executed"
        for phase in ("before", "after"):
            with self.subTest(phase=phase):
                self.env["ALLOY_CI_LOCK_TEST_PATH"] = str(self.root / f"inspection-{phase}")
                command = [str(SCRIPT), "--verify-clean-failure", "--", sys.executable, "-c",
                           f"import pathlib; pathlib.Path({str(marker)!r}).touch(); raise SystemExit(7)"]
                code = (
                    "import sys\nfrom unittest.mock import patch\n"
                    f"sys.path.insert(0,{str(SCRIPT.parent)!r})\n"
                    "import mac_locked_step as step\n"
                    f"sys.argv={command!r}\n"
                    f"with patch.object(step, {'runner_processes' if phase == 'before' else 'check_quiescence'!r}, side_effect=OSError('inspection unavailable')):\n"
                    " raise SystemExit(step.main())\n"
                )
                result = subprocess.run([sys.executable, "-c", code], env=self.env,
                                        capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("inspection unavailable", result.stdout + result.stderr)
                self.assertEqual(marker.exists(), phase == "after")
                if phase == "after":
                    self.assertEqual(result.returncode, 7)
                self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"dirty\n")

    def test_empty_or_interrupted_state_transitions_fail_closed(self):
        for transition in ("empty", "partial_dirty", "before_clean", "partial_clean", "signal_before_clean"):
            with self.subTest(transition=transition):
                env = self.env.copy()
                lock = self.root / f"lock-{transition}"
                env["ALLOY_CI_LOCK_TEST_PATH"] = str(lock)
                if transition == "empty":
                    lock.touch(mode=0o666)
                    lock.chmod(0o666)
                else:
                    env["ALLOY_CI_LOCK_TEST_TRANSITION"] = transition
                    broken = subprocess.run(
                        [sys.executable, str(SCRIPT), "--", sys.executable, "-c", "pass"],
                        env=env, capture_output=True, text=True, timeout=5,
                    )
                    self.assertEqual(broken.returncode, 143 if transition == "signal_before_clean" else 86, broken.stderr)
                    env.pop("ALLOY_CI_LOCK_TEST_TRANSITION")
                refused = subprocess.run(
                    [sys.executable, str(SCRIPT), "--", sys.executable, "-c", "pass"],
                    env=env, capture_output=True, text=True, timeout=5,
                )
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn("lease ended unexpectedly", refused.stderr)

    def test_simultaneous_first_use_publishes_complete_record(self):
        self.env["ALLOY_CI_LOCK_TEST_TRANSITION"] = "initial_race"
        children = [self.launch("pass"), self.launch("pass")]
        for child in children:
            _, err = child.communicate(timeout=5)
            self.assertEqual(child.returncode, 0, err)

    def test_signal_after_successful_step_reap_may_leave_clean_lease(self):
        self.env["ALLOY_CI_LOCK_TEST_TRANSITION"] = "signal_during_clean"
        child = self.launch("pass")
        _, err = child.communicate(timeout=5)
        self.assertEqual(child.returncode, 143, err)
        self.assertEqual(pathlib.Path(self.env["ALLOY_CI_LOCK_TEST_PATH"]).read_bytes(), b"clean\n")



class CollectorVerdictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "approval_storage_evidence", SCRIPT.parents[1] / "approval_storage_evidence.py")
        cls.collector = importlib.util.module_from_spec(spec)
        from unittest.mock import patch
        with patch.object(sys, "path", [str(SCRIPT.parents[1]), *sys.path]):
            spec.loader.exec_module(cls.collector)
        import ci.mac_host_processes
        cls.inspection = ci.mac_host_processes

    def test_only_completed_failed_test_summary_qualifies(self):
        summary = ("test result: FAILED. 22 passed; 1 failed; 0 ignored; finished in 1.41s\n\n"
                   "error: test failed, to rerun pass `-p harness-core --test shell_adapter`\n")
        with tempfile.TemporaryDirectory() as tmp:
            log = pathlib.Path(tmp) / "cargo.log"
            for command, status, output, expected in [
                (["cargo", "test"], 101, summary, True),
                (["cargo", "test"], -15, summary, False),
                (["cargo", "check"], 101, summary, False),
                (["cargo", "test"], 101, summary + "Caused by: signal 9\n", False),
                (["cargo", "test"], 101, "error: could not compile fixture\n", False),
            ]:
                with self.subTest(command=command, status=status, output=output):
                    log.write_text(output)
                    self.assertEqual(self.collector.libtest_failed(command, status, log), expected)

    def test_unrelated_process_does_not_block_ci_cleanup(self):
        class Probe:
            pid = 99
            returncode = 0

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def communicate(self, timeout):
                return ("10 Thu Dec  3 07:00:00 2026\n"
                        "11 Thu Dec  3 07:00:01 2026\n"
                        "12 Thu Dec  3 07:00:02 2026\n", None)

        coalitions = {10: 7, 11: 8, 12: 7}
        with patch.object(self.inspection.sys, "platform", "darwin"), \
             patch.object(self.inspection.os, "getpid", return_value=10), \
             patch.object(self.inspection.subprocess, "Popen", return_value=Probe()) as ps, \
             patch.object(self.inspection, "_launchd_services", return_value={}), \
             patch.object(self.inspection, "_resource_coalition",
                          side_effect=coalitions.__getitem__):
            before = self.inspection.runner_processes()
        self.assertEqual(set(before), {10, 12})
        self.assertNotIn(11, before)
        self.assertEqual(ps.call_args.args[0][:2], ["/bin/ps", "-A"])

    def test_failed_coalition_inspection_keeps_lease_dirty(self):
        with patch.object(self.inspection.sys, "platform", "darwin"), \
             patch.object(self.inspection, "_resource_coalition",
                          side_effect=OSError("coalition unavailable")):
            with self.assertRaisesRegex(OSError, "coalition unavailable"):
                self.inspection.runner_processes()

    def test_exited_pid_and_zero_coalition_are_handled_separately(self):
        with patch.object(self.inspection, "_proc_pidinfo", return_value=lambda *_: -1), \
             patch.object(self.inspection.ctypes, "get_errno", return_value=errno.ESRCH):
            self.assertIsNone(self.inspection._resource_coalition(20))
        with patch.object(self.inspection, "_proc_pidinfo", return_value=lambda *_: 40):
            with self.assertRaisesRegex(OSError, "missing resource coalition"):
                self.inspection._resource_coalition(20)

    def test_new_launchd_service_prevents_lease_release(self):
        before = {1: "original", "launchd:gui/501:baseline": "baseline"}
        after = {**before, "launchd:gui/501:ci-created": "42"}
        with patch.object(self.inspection, "runner_processes", return_value=after), \
             patch.object(self.inspection, "_user_launchd_service", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "ci-created"):
                self.inspection.check_quiescence(before, settle_seconds=0)

    def test_idle_and_system_managed_launchd_services_are_not_survivors(self):
        class Result:
            def __init__(self, output):
                self.stdout = output
                self.stderr = ""
                self.returncode = 0
        domain = "gui/501"
        listing = ("gui/501 = {\n\tservices = {\n"
                   "\t\t       0      0 \tcom.layerdynamics.alloy.broker.idle\n"
                   "\t\t      42      - \tci-running\n\t}\n}\n")
        with patch.object(self.inspection.os, "getuid", return_value=501), \
             patch.object(self.inspection.subprocess, "run",
                          side_effect=[Result(listing), Result(listing)]):
            services = self.inspection._launchd_services()
        self.assertNotIn(f"launchd:{domain}:com.layerdynamics.alloy.broker.idle", services)
        self.assertEqual(services[f"launchd:{domain}:ci-running"], "42")
        for detail in ("\tpath = /System/Library/LaunchAgents/apple.plist\n",
                       "\tpath = (submitted by runningboardd.415)\n\tmanaged_by = com.apple.runningboard\n"):
            with self.subTest(detail=detail), patch.object(
                self.inspection.subprocess, "run", return_value=Result(detail)
            ):
                self.assertFalse(self.inspection._user_launchd_service("launchd:gui/501:unrelated"))
        with patch.object(self.inspection.subprocess, "run",
                          return_value=Result("\tpath = /private/tmp/ci-owned.plist\n")) as inspect:
            self.assertTrue(self.inspection._user_launchd_service("launchd:gui/501:ci-running"))
        self.assertEqual(inspect.call_args.args[0],
                         ["/bin/launchctl", "print", "gui/501/ci-running"])

    def test_both_snapshots_must_show_no_new_or_reused_pids(self):
        from unittest.mock import patch
        before = {1: "original", 2: "exited"}
        clean = {1: "original"}
        for final in [{1: "original", 3: "detached"}, {1: "reused"}, OSError("ps failed")]:
            with self.subTest(final=final), patch.object(
                self.inspection, "runner_processes", side_effect=[clean, final]
            ), self.assertRaises((RuntimeError, OSError)):
                self.collector.check_quiescence(before, settle_seconds=0)
        with patch.object(self.inspection, "runner_processes", side_effect=[clean, clean]):
            self.collector.check_quiescence(before)

    def test_transient_process_resets_required_consecutive_clear_snapshots(self):
        from unittest.mock import patch
        before = {1: "original"}
        busy = {1: "original", 2: "finishing"}
        # A clear sample followed by a transient process cannot count as two
        # clear samples. Both final samples must independently be clear.
        with patch.object(self.inspection, "runner_processes", side_effect=[before, busy, before, before]) as inspect:
            self.collector.check_quiescence(before)
        self.assertEqual(inspect.call_count, 4)


if __name__ == "__main__":
    unittest.main()
