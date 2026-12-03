#!/bin/sh
# Keep the local Actions installation and its state in this checkout.
set -eu
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
runner_root="$repo_root/.local-runner"
if [ ! -f "$runner_root/svc.sh" ]; then
  echo "Local GitHub Actions runner is missing: $runner_root" >&2
  exit 1
fi
cd "$runner_root"
exec /bin/bash ./svc.sh "$@"
