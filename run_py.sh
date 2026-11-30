#!/usr/bin/env bash
# Run a script from this repo with the repo importable as `smlm_clustering`.
# Same path problem as run_tests.sh: the directory name contains a hyphen,
# which is not a legal module name.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKGROOT="$(mktemp -d)"
trap 'rm -rf "$PKGROOT"' EXIT
ln -s "$REPO" "$PKGROOT/smlm_clustering"
SCRIPT="$1"; shift
cd "$REPO"
PYTHONPATH="$PKGROOT${PYTHONPATH:+:$PYTHONPATH}" exec python3 "$SCRIPT" "$@"
