#!/usr/bin/env bash
# Run the test suite.
#
# The package uses relative imports (`from ..core.null_models import ...`) and so
# must be importable as `smlm_clustering`, but this repository's directory is
# named `smlm-clustering` (a hyphen is not legal in a module name). This script
# builds a throwaway package root containing a correctly-named symlink and runs
# pytest from there, so the suite works regardless of where the repo is checked
# out. Without it, pytest fails at collection with
# "ImportError: attempted relative import beyond top-level package".
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKGROOT="$(mktemp -d)"
trap 'rm -rf "$PKGROOT"' EXIT
ln -s "$REPO" "$PKGROOT/smlm_clustering"

cd "$PKGROOT"
exec python3 -m pytest smlm_clustering/tests/ "$@"
