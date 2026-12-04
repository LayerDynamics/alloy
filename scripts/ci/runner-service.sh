#!/bin/sh
set -eu
control=/Library/AlloyCI/releases/98da78d31311024191fac8e02751f2bfd3a5457a/runner-service.sh
if [ ! -f "$control" ]; then
  echo "Protected runner supervision is not installed: $control" >&2
  exit 1
fi
exec /bin/bash "$control" "$@"
