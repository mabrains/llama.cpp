#!/usr/bin/env bash
# Lint for the fork's push gate, step 3 (offline).
#
#   lint.sh [--base <rev>] [--all]
#
#   --base <rev>  lint the files changed from <rev> to HEAD (default origin/build-optimizer)
#   --all         flake8 and shellcheck on every Python and shell file under tools/optimizer
#
# Steps, in order (each printed as "== <step> =="):
#   1. flake8 on tools/optimizer with max-line-length and ignore read from the tree's .flake8
#   2. editorconfig-checker 3.0.3 on the changed files
#   3. clang-format 18.1.8 on the changed C/C++/CUDA hunks: "ok" or "DIFFERS" per hunk
#   4. shellcheck on the changed shell scripts (all of them with --all)
#
# Exit 0 only when every step passed. Otherwise exit 1 and the last line names the failing steps.
# All tools run through uvx --offline: nothing is downloaded. Set UV_CACHE_DIR to the uv cache that holds the
# tools if it is not the default one. If the cache is empty, the first run needs the user's approval.

set -euo pipefail

usage() {
    echo "usage: $0 [--base <rev>] [--all]" >&2
    exit 2
}

BASE="origin/build-optimizer"
ALL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --base)
            [ $# -ge 2 ] || usage
            BASE="$2"
            shift 2
            ;;
        --all)
            ALL=1
            shift
            ;;
        -h | --help)
            usage
            ;;
        *)
            usage
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$ROOT"

# An unknown base would make git diff fail inside a process substitution, where set -e cannot see it.
if ! git rev-parse --verify -q "$BASE^{commit}" >/dev/null; then
    echo "lint: unknown base revision: $BASE" >&2
    exit 2
fi

FAILED=()

# The tree's .flake8 holds the settings; read them so no number is duplicated here.
read_flake8_key() {
    sed -n -E "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*(.*[^[:space:]])[[:space:]]*$/\1/p" .flake8 | head -n 1
}

# Changed files from BASE to HEAD (committed content), one per line, added/copied/modified/renamed only.
# Arguments are pathspecs; none means every changed file.
changed_files() {
    git diff --name-only --diff-filter=ACMR "$BASE" HEAD -- "$@"
}

step_flake8() {
    echo "== flake8 =="
    local mll ign
    mll="$(read_flake8_key max-line-length)"
    ign="$(read_flake8_key ignore | tr -d ' ')"
    if [ -z "$mll" ] || [ -z "$ign" ]; then
        echo "flake8: cannot read max-line-length or ignore from .flake8 (format changed?)"
        return 1
    fi
    # --isolated: the tree's .flake8 excludes tools/, so its exclude list is not read; the two settings are passed.
    uvx --offline --python 3.12 flake8 --isolated --max-line-length "$mll" --ignore "$ign" tools/optimizer || return 1
    echo "flake8: ok (tools/optimizer, max-line-length $mll)"
}

step_editorconfig() {
    echo "== editorconfig =="
    local files=()
    local f
    while IFS= read -r f; do
        case "$f" in
            *.gguf | *.bin | *.png | *.jpg | *.jpeg) ;;
            *) files+=("$f") ;;
        esac
    done < <(changed_files)
    if [ "${#files[@]}" -eq 0 ]; then
        echo "editorconfig-checker: no changed files"
        return 0
    fi
    uvx --offline --from editorconfig-checker==3.0.3 ec "${files[@]}" || return 1
    echo "editorconfig-checker: ok (${#files[@]} files)"
}

step_clang_format() {
    echo "== clang_format =="
    local bad=0 total=0 f start count line_range
    local hunks
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        # Changed hunks in HEAD's line numbers (-U0), as "start count"; count 0 means no added lines.
        hunks="$(git diff -U0 "$BASE" HEAD -- "$f" | sed -n -E 's/^@@ -[0-9,]+ \+([0-9]+)(,([0-9]+))? @@.*/\1 \3/p')"
        [ -n "$hunks" ] || continue
        while read -r start count; do
            count="${count:-1}"
            [ "$count" -gt 0 ] || continue
            total=$((total + 1))
            line_range="$start:$((start + count - 1))"
            # clang-format --lines formats only the given range (like clang-format-diff); the file is
            # unchanged there when the output equals the input. Whole-file output is compared, so earlier
            # reflows cannot shift the line numbers.
            if uvx --offline --from clang-format==18.1.8 clang-format --style=file --lines="$line_range" -- "$f" \
                | cmp -s - "$f"; then
                echo "clang-format ok: $f:$line_range"
            else
                echo "clang-format DIFFERS: $f:$line_range"
                bad=$((bad + 1))
            fi
        done <<<"$hunks"
    done < <(changed_files '*.cpp' '*.h' '*.hpp' '*.cc' '*.cu' '*.cuh' '*.c')
    if [ "$total" -eq 0 ]; then
        echo "clang-format: no changed C/C++/CUDA hunks"
        return 0
    fi
    if [ "$bad" -gt 0 ]; then
        echo "clang-format: $bad of $total hunks DIFFER"
        return 1
    fi
    echo "clang-format: ok ($total hunks)"
}

step_shellcheck() {
    echo "== shellcheck =="
    local files=()
    local f
    if [ "$ALL" -eq 1 ]; then
        while IFS= read -r f; do
            files+=("$f")
        done < <(git ls-files -- 'tools/optimizer/*.sh')
    else
        while IFS= read -r f; do
            files+=("$f")
        done < <(changed_files '*.sh')
    fi
    if [ "${#files[@]}" -eq 0 ]; then
        echo "shellcheck: no shell scripts"
        return 0
    fi
    shellcheck "${files[@]}" || return 1
    echo "shellcheck: ok (${#files[@]} files)"
}

run_step() {
    local name="$1"
    shift
    local rc=0
    "$@" || rc=$?
    if [ "$rc" -ne 0 ]; then
        FAILED+=("$name")
    fi
}

echo "lint: base $BASE, mode $([ "$ALL" -eq 1 ] && echo all || echo changed), tree $ROOT"
run_step flake8 step_flake8
run_step editorconfig-checker step_editorconfig
run_step clang-format step_clang_format
run_step shellcheck step_shellcheck

if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "lint FAILED: ${FAILED[*]}"
    exit 1
fi
echo "lint: all steps passed"
