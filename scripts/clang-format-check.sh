#!/usr/bin/env bash
# Check clang-format on committed blobs (immune to core.autocrlf=true making
# the working tree CRLF while the repository blob is LF).
#
# Usage:
#   scripts/clang-format-check.sh [base-ref]
# Default base-ref is the merge-base with origin/master, falling back to
# upstream/master, master, then HEAD~1. The clang-format binary can be
# overridden with CLANG_FORMAT=/path/to/clang-format.
#
# Requires bash (Git Bash on Windows) and pipefail so clang-format's exit
# status is not masked by the pipe.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [ "$#" -ge 1 ]; then
  BASE="$1"
elif git rev-parse --verify --quiet origin/master >/dev/null; then
  BASE="$(git merge-base HEAD origin/master)"
elif git rev-parse --verify --quiet upstream/master >/dev/null; then
  BASE="$(git merge-base HEAD upstream/master)"
elif git rev-parse --verify --quiet master >/dev/null; then
  BASE="$(git merge-base HEAD master)"
else
  BASE="$(git rev-parse --verify --quiet HEAD~1 || git rev-parse HEAD)"
fi
CLANG_FORMAT="${CLANG_FORMAT:-clang-format}"
status=0

if ! git rev-parse --verify --quiet "$BASE" >/dev/null; then
  echo "clang-format-check: invalid base ref: $BASE" >&2
  exit 2
fi
if ! command -v "$CLANG_FORMAT" >/dev/null 2>&1; then
  echo "clang-format-check: clang-format not found: $CLANG_FORMAT" >&2
  exit 2
fi

while IFS= read -r file; do
  [ -z "$file" ] && continue
  case "$file" in
    *.cc|*.h|*.cpp|*.hpp)
      if ! git show "HEAD:$file" | "$CLANG_FORMAT" --style=file \
           --assume-filename="$file" --dry-run --Werror; then
        echo "clang-format: $file" >&2
        status=1
      fi
      ;;
  esac
done < <(git diff --name-only --diff-filter=ACMR "$BASE...HEAD" -- \
           'src/neural/backends/vulkan/' 'scripts/spv_header.py')

# Guard against whitespace/conflict-marker errors in the changed Vulkan files
# only, and report git's own message instead of swallowing it.
if ! diff_output="$(git -c core.autocrlf=false diff --check "$BASE...HEAD" -- \
    'src/neural/backends/vulkan/' 'scripts/spv_header.py' 2>&1)"; then
  printf '%s\n' "$diff_output" >&2
  echo "git diff --check reported whitespace/conflict errors" >&2
  status=1
fi

exit "$status"
