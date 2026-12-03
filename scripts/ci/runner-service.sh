#!/bin/sh
# Manage launchd directly: the vendor svc.sh writes outside this checkout.
set -eu
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
runner_root="$repo_root/.local-runner"
if [ ! -f "$runner_root/.runner" ] || [ ! -f "$runner_root/runsvc.sh" ]; then
  echo "Local GitHub Actions runner is missing: $runner_root" >&2
  exit 1
fi
exec python3 -B "$repo_root/scripts/ci/runner_service.py" "$runner_root" "$@"
