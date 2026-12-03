"""Regression for a failed job hidden by an unfinished workflow."""

import importlib.util
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "actions_status.py"
spec = importlib.util.spec_from_file_location("actions_status", SCRIPT)
actions_status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(actions_status)


class ActionsStatusTests(unittest.TestCase):
    def status_fixture(self, *, event="pull_request", conclusion="success",
                       job_conclusion="success", change_head=False, rerun=False):
        run = {"id": 55, "name": "ci", "run_attempt": 1, "head_sha": "candidate",
               "event": event, "status": "completed", "conclusion": conclusion}
        jobs = {"total_count": 1, "jobs": [
            {"id": 9, "run_id": 55, "run_attempt": 1, "name": "macOS",
             "status": "completed", "conclusion": job_conclusion, "steps": []}]}
        reads = {"pr": 0, "latest": 0}

        def fixture(url):
            if url.endswith("/pulls/120"):
                reads["pr"] += 1
                sha = "new-head" if change_head and reads["pr"] == 2 else "candidate"
                return {"head": {"sha": sha}}, ""
            if url.endswith("/actions/runs/55"):
                reads["latest"] += 1
                attempt = 2 if rerun and reads["latest"] == 2 else 1
                return {**run, "run_attempt": attempt}, ""
            if url.endswith("/attempts/1"):
                return run, ""
            if url.endswith("/attempts/1/jobs?per_page=100"):
                return jobs, ""
            raise AssertionError(url)

        return fixture

    def run_report(self, fixture, *extra):
        output = io.StringIO()
        with patch.object(actions_status, "fetch_json", side_effect=fixture), redirect_stdout(output):
            code = actions_status.main(["--pr", "120", "--run", "55", *extra])
        return code, json.loads(output.getvalue())

    def test_changed_pr_head_cannot_report_success(self):
        code, report = self.run_report(self.status_fixture(change_head=True))
        self.assertEqual(code, 1)
        self.assertEqual(report["runs"][0]["verdict"], "stale_head")
        self.assertEqual(report["pr_head"], "new-head")

    def test_new_attempt_cannot_report_old_success_unless_pinned(self):
        code, report = self.run_report(self.status_fixture(rerun=True))
        self.assertEqual(code, 1)
        self.assertEqual(report["runs"][0]["verdict"], "stale_attempt")
        code, report = self.run_report(self.status_fixture(rerun=True), "--attempt", "55:1")
        self.assertEqual(code, 0)
        self.assertEqual(report["runs"][0]["latest_attempt"], 2)

    def test_duplicate_runs_are_rejected(self):
        with patch.object(actions_status, "fetch_json") as fetch, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                actions_status.main(["--pr", "120", "--run", "55", "--run", "55"])
        self.assertEqual(caught.exception.code, 2)
        fetch.assert_not_called()

    def test_non_pr_run_cannot_report_success(self):
        code, report = self.run_report(self.status_fixture(event="push"))
        self.assertEqual(code, 3)
        self.assertEqual(report["runs"][0]["verdict"], "wrong_event")

    def test_startup_failure_is_reported(self):
        code, report = self.run_report(self.status_fixture(conclusion="failure",
                                                            job_conclusion="startup_failure"))
        self.assertEqual(code, 1)
        self.assertEqual(report["runs"][0]["verdict"], "failed_jobs")

    def test_changed_job_count_preserves_visible_failure_without_success(self):
        fixture = self.status_fixture(conclusion="failure", job_conclusion="failure")

        def pages(url):
            if url.endswith("/attempts/1/jobs?per_page=100"):
                page = {"total_count": 101, "jobs": [
                    {"id": 9, "run_id": 55, "run_attempt": 1, "name": "macOS",
                     "status": "completed", "conclusion": "failure", "steps": []}]}
                return page, '<https://example.test/page2>; rel="next"'
            if url == "https://example.test/page2":
                return {"total_count": 102, "jobs": []}, ""
            return fixture(url)

        code, report = self.run_report(pages)
        self.assertEqual(code, 1)
        self.assertEqual(report["runs"][0]["verdict"], "failed_jobs")
        self.assertFalse(report["runs"][0]["complete_job_listing"])

    def test_incomplete_job_listing_cannot_report_success(self):
        fixture = self.status_fixture()

        def incomplete(url):
            if url.endswith("/attempts/1/jobs?per_page=100"):
                page, _ = fixture(url)
                return {**page, "total_count": 2}, ""
            return fixture(url)

        code, report = self.run_report(incomplete)
        self.assertEqual(code, 2)
        self.assertEqual(report["runs"][0]["verdict"], "incomplete_jobs")

    def test_connection_error_uses_unavailable_exit(self):
        with patch.object(actions_status, "fetch_json", side_effect=TimeoutError("timed out")):
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(actions_status.main(["--pr", "120", "--run", "55"]), 2)
        self.assertIn("Actions status unavailable", error.getvalue())

    def test_failed_step_is_reported_before_job_concludes(self):
        run = {"id": 43, "name": "ci", "run_attempt": 1,
               "head_sha": "candidate", "event": "pull_request",
               "status": "in_progress", "conclusion": None}
        jobs = {"total_count": 2, "jobs": [
            {"id": 3, "run_id": 43, "run_attempt": 1, "name": "macOS",
             "status": "in_progress", "conclusion": None, "steps": [
                 {"number": 3, "name": "Clean source", "conclusion": "failure"}]},
            {"id": 4, "run_id": 43, "run_attempt": 1, "name": "Linux",
             "status": "in_progress", "conclusion": None, "steps": []}]}

        def fixture(url):
            if url.endswith("/pulls/120"):
                return {"head": {"sha": "candidate"}}, ""
            if url.endswith("/actions/runs/43") or url.endswith("/attempts/1"):
                return run, ""
            if url.endswith("/attempts/1/jobs?per_page=100"):
                return jobs, ""
            raise AssertionError(url)

        output = io.StringIO()
        with patch.object(actions_status, "fetch_json", side_effect=fixture), redirect_stdout(output):
            code = actions_status.main(["--pr", "120", "--run", "43"])
        report = json.loads(output.getvalue())
        self.assertEqual(code, 1)
        self.assertEqual(report["runs"][0]["verdict"], "failed_jobs")
        self.assertEqual(report["runs"][0]["jobs"][0]["conclusion"], None)
        self.assertEqual(report["runs"][0]["jobs"][0]["first_failed_step"]["name"],
                         "Clean source")

    def test_failed_job_is_reported_while_sibling_runs(self):
        run = {"id": 42, "name": "approval-storage-evidence", "run_attempt": 1,
               "head_sha": "candidate", "event": "pull_request",
               "status": "in_progress", "conclusion": None}
        jobs = {"total_count": 2, "jobs": [
            {"id": 1, "run_id": 42, "run_attempt": 1, "name": "macOS",
             "status": "completed", "conclusion": "failure", "steps": [
                 {"number": 1, "name": "Checkout", "conclusion": "success"},
                 {"number": 2, "name": "Collect", "conclusion": "failure"}]},
            {"id": 2, "run_id": 42, "run_attempt": 1, "name": "Linux",
             "status": "in_progress", "conclusion": None, "steps": []}]}

        def fixture(url):
            if url.endswith("/pulls/120"):
                return {"head": {"sha": "candidate"}}, ""
            if url.endswith("/actions/runs/42") or url.endswith("/attempts/1"):
                return run, ""
            if url.endswith("/attempts/1/jobs?per_page=100"):
                return jobs, ""
            raise AssertionError(url)

        output = io.StringIO()
        with patch.object(actions_status, "fetch_json", side_effect=fixture), redirect_stdout(output):
            code = actions_status.main(["--pr", "120", "--run", "42"])
        report = json.loads(output.getvalue())
        self.assertEqual(code, 1)
        self.assertEqual(report["runs"][0]["verdict"], "failed_jobs")
        self.assertEqual(report["runs"][0]["workflow_status"], "in_progress")
        self.assertEqual(report["runs"][0]["jobs"][0]["first_failed_step"],
                         {"number": 2, "name": "Collect"})
        self.assertEqual(report["runs"][0]["jobs"][1]["status"], "in_progress")


if __name__ == "__main__":
    unittest.main()
