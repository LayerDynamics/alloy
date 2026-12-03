"""Regression for a failed job hidden by an unfinished workflow."""

import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "actions_status.py"
spec = importlib.util.spec_from_file_location("actions_status", SCRIPT)
actions_status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(actions_status)


class ActionsStatusTests(unittest.TestCase):
    def test_failed_step_is_reported_before_job_concludes(self):
        run = {"id": 43, "name": "ci", "run_attempt": 1,
               "head_sha": "candidate", "status": "in_progress", "conclusion": None}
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
               "head_sha": "candidate", "status": "in_progress", "conclusion": None}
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
