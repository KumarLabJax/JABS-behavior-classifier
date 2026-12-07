#!/usr/bin/env bash
# Build or preview the online documentation.
#
# The user guide has one source: src/jabs/resources/docs/user_guide/, which ships in the
# package for the in-app help viewer. Zensical only reads docs/ and skips a symlinked
# directory, so this script copies the guide to docs/user-guide/ (gitignored) first.
# Edit the package copy; docs/user-guide/ is overwritten on every run.
#
# Usage:
#   ./dev/docs.sh copy    # copy the user guide only (CI runs this before its build)
#   ./dev/docs.sh build   # copy, then build the site into site/
#   ./dev/docs.sh serve   # copy, then preview the site locally
#
# `serve` does not pick up later edits to the package copy; rerun it after editing.

set -euo pipefail

cd "$(dirname "$0")/.."

SRC="src/jabs/resources/docs/user_guide"
DEST="docs/user-guide"

copy_user_guide() {
    rm -rf "$DEST"
    cp -R "$SRC" "$DEST"
    echo "Copied $SRC -> $DEST"
}

case "${1:-}" in
    copy)
        copy_user_guide
        ;;
    build)
        copy_user_guide
        uv run --only-group docs zensical build --clean
        ;;
    serve)
        copy_user_guide
        uv run --only-group docs zensical serve
        ;;
    *)
        echo "Usage: $0 {copy|build|serve}" >&2
        exit 2
        ;;
esac
