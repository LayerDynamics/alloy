#!/usr/bin/env python3
"""Report a PR's Actions runs without hiding failed jobs in active workflows."""

import argparse
import json
import os
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


API = "https://api.github.com"
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
LINK_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')


def fetch_json(url):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "Alloy-Actions-status"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urlopen(Request(url, headers=headers), timeout=15) as response:
        return json.load(response), response.headers.get("Link", "")


def fetch_jobs(repo, run_id, attempt):
    url = f"{API}/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100"
    jobs = []
    expected_count = None
    while url:
        page, link = fetch_json(url)
        if expected_count is None:
            expected_count = page["total_count"]
        elif page["total_count"] != expected_count:
            raise ValueError(f"run {run_id} attempt {attempt}: job count changed during pagination")
        jobs.extend(page["jobs"])
        next_page = LINK_NEXT.search(link)
        url = next_page.group(1) if next_page else None
    if len(jobs) != expected_count or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError(f"run {run_id} attempt {attempt}: incomplete or duplicate job listing")
    return jobs


def summarize(repo, pr_number, run_ids, attempts):
    pr, _ = fetch_json(f"{API}/repos/{repo}/pulls/{pr_number}")
    head = pr["head"]["sha"]
    reports = []
    for run_id in run_ids:
        latest, _ = fetch_json(f"{API}/repos/{repo}/actions/runs/{run_id}")
        attempt = attempts.get(run_id, latest["run_attempt"])
        if not 1 <= attempt <= latest["run_attempt"]:
            raise ValueError(f"run {run_id}: attempt {attempt} is outside 1..{latest['run_attempt']}")
        run, _ = fetch_json(f"{API}/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}")
        if run["run_attempt"] != attempt or run["id"] != run_id:
            raise ValueError(f"run {run_id}: attempt identity mismatch")
        jobs = fetch_jobs(repo, run_id, attempt)
        if not jobs and run["status"] == "completed":
            raise ValueError(f"run {run_id} attempt {attempt}: completed run has no jobs")
        job_rows = []
        for job in jobs:
            if job.get("run_attempt") != attempt or job.get("run_id") != run_id:
                raise ValueError(f"run {run_id}: job attempt identity mismatch")
            failed = next((step for step in job.get("steps", [])
                           if step.get("conclusion") in {"failure", "timed_out"}), None)
            job_rows.append({"id": job["id"], "name": job["name"],
                             "status": job["status"], "conclusion": job.get("conclusion"),
                             "first_failed_step": ({"number": failed["number"], "name": failed["name"]}
                                                   if failed else None)})
        failures = [job for job in job_rows if job["conclusion"] in {"failure", "timed_out"}
                    or job["first_failed_step"] is not None]
        incomplete = [job for job in job_rows if job["status"] != "completed"]
        same_head = run["head_sha"] == head
        # A completed failed job is reportable even before the workflow concludes.
        verdict = ("stale_head" if not same_head else "failed_jobs" if failures else
                   "in_progress" if incomplete or run["status"] != "completed" else
                   "success" if run["conclusion"] == "success" else
                   run.get("conclusion") or "unknown")
        reports.append({"run_id": run_id, "name": run["name"], "attempt": attempt,
                        "latest_attempt": latest["run_attempt"], "run_head": run["head_sha"],
                        "matches_pr_head": same_head, "workflow_status": run["status"],
                        "workflow_conclusion": run.get("conclusion"), "verdict": verdict,
                        "jobs": job_rows})
    return {"repository": repo, "pr": pr_number, "pr_head": head, "runs": reports}


def parse_attempt(value):
    run_id, separator, attempt = value.partition(":")
    if not separator:
        raise argparse.ArgumentTypeError("use RUN_ID:ATTEMPT")
    try:
        return int(run_id), int(attempt)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("run and attempt must be integers") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="LayerDynamics/alloy")
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--run", type=int, action="append", required=True,
                        help="workflow run ID; repeat for every required workflow")
    parser.add_argument("--attempt", type=parse_attempt, action="append", default=[],
                        help="pin an earlier attempt as RUN_ID:ATTEMPT")
    args = parser.parse_args(argv)
    if not REPO.fullmatch(args.repo) or args.pr < 1 or any(run < 1 for run in args.run):
        parser.error("repo must be OWNER/NAME and PR/run IDs must be positive")
    attempts = dict(args.attempt)
    if len(attempts) != len(args.attempt) or set(attempts) - set(args.run):
        parser.error("each --attempt must refer to one --run exactly once")
    try:
        result = summarize(args.repo, args.pr, args.run, attempts)
    except (HTTPError, URLError, KeyError, ValueError) as exc:
        print(f"Actions status unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    verdicts = [run["verdict"] for run in result["runs"]]
    if any(verdict in {"failed_jobs", "stale_head", "failure", "timed_out"}
           for verdict in verdicts):
        return 1
    return 0 if all(verdict == "success" for verdict in verdicts) else 3


if __name__ == "__main__":
    raise SystemExit(main())
