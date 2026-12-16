#!/usr/bin/env bash
# Runbook script for the production machine: detect (redacted), quiet check, build options, build, verify-build,
# check-load and, only with --tune, the tuning steps; then one archive of redacted outputs.
#
#   run_on_target.sh --work <dir> [--config <file>] [--target name=model.gguf ...] [--bin-dir <bin>]
#                    [--store <file>] [--tune] [--skip-build] [--detect-measure none|quick|full] [--skip-quiet] [--help]
#
#   --work <dir>      work directory (outside the source tree; profiles carry host and user names)
#   --config <file>   optimizer config JSON (batch mode). For an offline configure set "fetchcontent_dir" to a folder
#                     that holds the CCCL checkout, or pass FETCHCONTENT_SOURCE_DIR_CCCL=<dir> in "extra_cmake".
#                     The script itself uses no network.
#   --target n=path   a model present on this machine (repeatable). Without any target the model steps are skipped.
#   --bin-dir <bin>   the bin directory of the build to check (default: the union build the build step writes)
#   --store <file>    the measurement store (default: the config's measurements_store); its records join the bundle
#   --skip-build      dry run: skip build-options and build, and verify-build (it has no --bin-dir; its skip is logged);
#                     requires --bin-dir, which check-load then uses (only with --target)
#   --detect-measure  none|quick|full (default quick): detect --measure. none only enumerates devices, no benchmark runs
#   --skip-quiet      skip the quiet step (logged as skipped; the step itself never fails on a busy machine)
#   --tune            ALSO run tune-run and presets. This measures speed (tokens per second) and takes hours.
#
# Output: <work>/deploy/logs/<step>.log, <work>/deploy/bundle_<date>.tar.gz (redacted: no host, user, paths, UUIDs).
# Every step is logged; the first failing step stops the run, and the bundle of what exists is still written.
# Nothing measured here is a default anywhere else, and nothing from the machine that built this script is in it.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT="$HERE/.."
# RUN_ON_TARGET_OPTIMIZE: path of optimize.py to call instead of the real one (used only by the self-test)
OPTIMIZE_PY="${RUN_ON_TARGET_OPTIMIZE:-$OPT/optimize.py}"

usage() {
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

# redact_bundle <folder>: redact every file of the folder in place (opt/redact.py), then fail if anything identifying is
# left. REDACT_EXTRA (comma-separated) adds names to remove.
redact_bundle() {
    python3 -I "$HERE/redact_bundle.py" "$1"
}

opt() {
    python3 -I "$OPTIMIZE_PY" --work-dir "$WORK" "${CFG[@]}" "$@"
}

# step <name> <command...>: run one step with its log
step() {
    local name="$1"
    shift
    echo "== $name =="
    if "$@" >"$LOGS/$name.log" 2>&1; then
        echo "   ok ($LOGS/$name.log)"
    else
        echo "   FAILED, see $LOGS/$name.log" >&2
        return 1
    fi
}

pack() {
    local stage="$WORK/deploy/bundle_src" date_tag
    date_tag="$(date +%Y%m%d_%H%M%S)"
    rm -rf "$stage"
    mkdir -p "$stage/logs" "$stage/store"
    cp -f "$LOGS"/*.log "$stage/logs/" 2>/dev/null || true
    [ -f "$WORK/profile.redacted.json" ] && cp -f "$WORK/profile.redacted.json" "$stage/"
    [ -n "$STORE" ] && [ -f "$STORE" ] && cp -f "$STORE" "$stage/store/measurements.jsonl"
    redact_bundle "$stage"
    tar czf "$WORK/deploy/bundle_$date_tag.tar.gz" -C "$stage" .
    echo "bundle: $WORK/deploy/bundle_$date_tag.tar.gz"
}

main() {
    WORK="" CONFIG="" BIN="" STORE="" TUNE=0 SKIP_BUILD=0 SKIP_QUIET=0 MEASURE=quick
    TARGETS=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --work) WORK="${2:?}"; shift 2 ;;
            --config) CONFIG="${2:?}"; shift 2 ;;
            --target) TARGETS+=(--target "${2:?}"); shift 2 ;;
            --bin-dir) BIN="${2:?}"; shift 2 ;;
            --store) STORE="${2:?}"; shift 2 ;;
            --tune) TUNE=1; shift ;;
            --skip-build) SKIP_BUILD=1; shift ;;
            --skip-quiet) SKIP_QUIET=1; shift ;;
            --detect-measure) MEASURE="${2:?}"; shift 2 ;;
            -h | --help) usage ;;
            *) echo "unknown argument: $1" >&2; usage ;;
        esac
    done
    [ -n "$WORK" ] || usage
    case "$MEASURE" in none | quick | full) ;; *) echo "--detect-measure: none, quick or full" >&2; usage ;; esac
    if [ "$SKIP_BUILD" = 1 ] && [ -z "$BIN" ]; then
        echo "--skip-build requires --bin-dir" >&2
        usage
    fi
    mkdir -p "$WORK/deploy/logs"
    WORK="$(cd "$WORK" && pwd)"
    LOGS="$WORK/deploy/logs"
    CFG=()
    if [ -n "$CONFIG" ]; then
        CFG=(--batch --config "$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")")
        if [ -z "$STORE" ]; then
            STORE="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("measurements_store") or "")' "$CONFIG")"
        fi
    fi
    trap 'pack || echo "bundle failed" >&2' EXIT

    step detect opt detect --measure "$MEASURE" --redact "$WORK/profile.redacted.json"
    if [ "$SKIP_QUIET" = 1 ]; then
        echo "== quiet == skipped: --skip-quiet"
    else
        step quiet opt quiet
    fi
    local chk=()
    [ -n "$BIN" ] && chk=(--bin-dir "$BIN")
    if [ "$SKIP_BUILD" = 1 ]; then
        echo "== build-options == skipped: --skip-build"
        echo "== build == skipped: --skip-build"
        echo "== verify-build == skipped: --skip-build (verify-build has no --bin-dir)"
    else
        step build-options opt build-options "${TARGETS[@]}"
        step build opt build-union
        step verify-build opt verify-build "${TARGETS[@]}"
    fi
    if [ "${#TARGETS[@]}" -gt 0 ]; then
        step check-load opt check-load "${chk[@]}" "${TARGETS[@]}"
    else
        echo "== check-load == skipped: no --target"
    fi
    if [ "$TUNE" = 1 ] && [ "${#TARGETS[@]}" -gt 0 ]; then
        echo "NOTE: tune-run measures speed (tokens per second); it takes hours and needs a quiet machine."
        step tune-run opt tune-run "${TARGETS[@]}"
        step presets opt presets "${TARGETS[@]}"
    fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
