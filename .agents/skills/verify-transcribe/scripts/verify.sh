#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$ROOT"

usage() {
    cat <<'EOF'
Usage: verify.sh [--doctor | --fast | --full | --extended | --feature <id>[,<id>...]] [options]

Modes (choose exactly one):
  --doctor                  Read-only preflight of tools, lockfiles, wheel SHA-256, and unshare -Urn
  --fast                    Lock checks, ruff, ty --error-on-warning, suppression guard, unit + eval tests
  --full                    Fast checks + wheel build/audit + full offline pytest inside unshare -Urn (0 skips)
  --extended                Full CI parity: --full + branch/subprocess coverage + 14-mutant standing gate
  --feature <id>[,<id>...]  Run deduplicated mapped verification for one or more feature map entries (repeatable)

Options:
  --extended                With --feature, also run the 14-mutant gate and full isolation
  --no-build                With --feature, reuse existing dist/transcribe_filter-*.whl instead of rebuilding
  --require-wheel           With --doctor, fail if dist/transcribe_filter-*.whl is missing
  --evidence-dir <path>     Directory for proof logs/JUnit/summary (default: .audit/proof-<mode>-<ts>)
  -h, --help                Show this help

Environment:
  TRANSCRIBE_PYTEST_WORKERS Pytest xdist worker count for --full/--extended/--feature when xdist is installed
                            (default: 4; set 0 to disable xdist; accepts positive integer, auto, or logical)

Feature IDs:
  billing-and-policy | cache-and-dedup | wire-and-clients | media-and-rendering | provider-and-workers | eval-and-mutants
EOF
}

is_valid_feature() {
    case "$1" in
        billing-and-policy|cache-and-dedup|wire-and-clients|media-and-rendering|provider-and-workers|eval-and-mutants)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

MODE=""
FEATURES=()
EXTENDED=0
NO_BUILD=0
REQUIRE_WHEEL=0
EVIDENCE_DIR=""
VERIFY_RUN_TMP=""
SHM_TMP=""
PYTEST_TMP_ARGS=()
PYTEST_XDIST_ARGS=()
FEATURE_PATHS=()
FEATURE_RUN_MUTANTS=0

set_mode() {
    local next="$1"
    if [[ -n "$MODE" ]]; then
        echo "ERROR: conflicting modes --$MODE and --$next (choose one)" >&2
        exit 2
    fi
    MODE="$next"
}

append_unique_feature() {
    local feat="$1" existing
    for existing in ${FEATURES[@]+"${FEATURES[@]}"}; do
        if [[ "$existing" == "$feat" ]]; then
            return 0
        fi
    done
    FEATURES+=("$feat")
}

parse_feature_arg() {
    local raw="$1"
    if [[ -z "$raw" || "$raw" == ,* || "$raw" == *, || "$raw" == *,,* ]]; then
        echo "ERROR: invalid --feature value: '$raw'" >&2
        usage >&2
        exit 2
    fi
    local IFS=,
    local -a parts=()
    read -ra parts <<< "$raw"
    local feat
    for feat in "${parts[@]}"; do
        if ! is_valid_feature "$feat"; then
            echo "ERROR: unknown feature ID: $feat" >&2
            usage >&2
            exit 2
        fi
        append_unique_feature "$feat"
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --doctor) set_mode "doctor" ;;
        --fast) set_mode "fast" ;;
        --full) set_mode "full" ;;
        --extended) EXTENDED=1 ;;
        --feature)
            shift
            [[ $# -gt 0 ]] || { echo "ERROR: --feature requires an ID" >&2; exit 2; }
            if [[ -n "$MODE" && "$MODE" != "feature" ]]; then
                echo "ERROR: conflicting modes --$MODE and --feature (choose one)" >&2
                exit 2
            fi
            MODE="feature"
            parse_feature_arg "$1"
            ;;
        --no-build) NO_BUILD=1 ;;
        --require-wheel) REQUIRE_WHEEL=1 ;;
        --evidence-dir)
            shift
            [[ $# -gt 0 ]] || { echo "ERROR: --evidence-dir requires a path" >&2; exit 2; }
            EVIDENCE_DIR="$1"
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [[ -z "$MODE" ]]; then
    if [[ $EXTENDED -eq 1 ]]; then
        MODE="extended"
    else
        usage >&2
        exit 2
    fi
elif [[ $EXTENDED -eq 1 && "$MODE" != "feature" ]]; then
    echo "ERROR: --extended can only be used standalone or with --feature <id> (got --$MODE --extended)" >&2
    exit 2
fi

if [[ $NO_BUILD -eq 1 && "$MODE" != "feature" ]]; then
    echo "ERROR: --no-build is only valid with --feature <id>" >&2
    exit 2
fi
if [[ $REQUIRE_WHEEL -eq 1 && "$MODE" != "doctor" ]]; then
    echo "ERROR: --require-wheel is only valid with --doctor" >&2
    exit 2
fi
if [[ -n "$EVIDENCE_DIR" && ( "$MODE" == "fast" || "$MODE" == "doctor" ) ]]; then
    echo "ERROR: --evidence-dir is only valid with --full, --extended, or --feature" >&2
    exit 2
fi

validate_pytest_workers() {
    local workers="${TRANSCRIBE_PYTEST_WORKERS:-4}"
    if [[ "$workers" != "0" && ! "$workers" =~ ^([1-9][0-9]*|auto|logical)$ ]]; then
        echo "ERROR: invalid TRANSCRIBE_PYTEST_WORKERS='$workers' (expected 0, positive integer, auto, or logical)" >&2
        exit 2
    fi
}

resolve_pytest_xdist_args() {
    PYTEST_XDIST_ARGS=()
    local workers="${TRANSCRIBE_PYTEST_WORKERS:-4}"
    if [[ "$workers" == "0" ]]; then
        return 0
    fi
    if .venv/bin/python -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("xdist") else 1)' >/dev/null 2>&1; then
        PYTEST_XDIST_ARGS=(-n "$workers")
    fi
}

cleanup_verify_tmp() {
    if [[ -n "${VERIFY_RUN_TMP:-}" && -d "$VERIFY_RUN_TMP" ]]; then
        chmod -R u+rwx -- "$VERIFY_RUN_TMP" 2>/dev/null || true
        rm -rf -- "$VERIFY_RUN_TMP"
    fi
}

setup_verify_tmp() {
    trap cleanup_verify_tmp EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP

    SHM_TMP=""
    PYTEST_TMP_ARGS=()
    local min_kib=524288
    if [[ ${#PYTEST_XDIST_ARGS[@]} -gt 0 ]]; then
        min_kib=1048576
    fi
    if [[ -d /dev/shm && -w /dev/shm ]]; then
        local avail_kib
        avail_kib=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || true)
        if [[ "$avail_kib" =~ ^[0-9]+$ && "$avail_kib" -ge "$min_kib" ]]; then
            if SHM_TMP=$(mktemp -d "/dev/shm/transcribe-verify-$$-XXXXXX" 2>/dev/null); then
                VERIFY_RUN_TMP="$SHM_TMP"
                export TMPDIR="$SHM_TMP"
                export COVERAGE_FILE="$SHM_TMP/.coverage"
                PYTEST_TMP_ARGS=(--basetemp="$SHM_TMP/pytest")
                return 0
            fi
            SHM_TMP=""
        fi
    fi
    VERIFY_RUN_TMP=$(mktemp -d "${TMPDIR:-/tmp}/transcribe-verify-$$-XXXXXX")
}

print_runtime_config() {
    if [[ -n "$SHM_TMP" ]]; then
        echo "tmp: $SHM_TMP (tmpfs)"
    else
        echo "tmp: default (${TMPDIR:-/tmp})"
    fi
    if [[ ${#PYTEST_XDIST_ARGS[@]} -gt 0 ]]; then
        echo "pytest-xdist: ${PYTEST_XDIST_ARGS[*]}"
    fi
}

print_git_state() {
    local head dirty_count
    head=$(git rev-parse HEAD)
    dirty_count=$(git status --porcelain | wc -l | tr -d '[:space:]')
    echo "head: $head ($(git rev-parse --abbrev-ref HEAD))"
    if [[ "$dirty_count" -gt 0 ]]; then
        echo "tree: dirty ($dirty_count uncommitted path(s); NOT clean commit proof)"
        git status --short
    else
        echo "tree: clean"
    fi
}

resolve_evidence_dir() {
    local label="$1"
    if [[ -z "$EVIDENCE_DIR" ]]; then
        EVIDENCE_DIR="$ROOT/.audit/proof-${label}-$(date +%Y%m%d-%H%M%S)"
    elif [[ "$EVIDENCE_DIR" != /* ]]; then
        EVIDENCE_DIR="$ROOT/$EVIDENCE_DIR"
    fi
    mkdir -p "$EVIDENCE_DIR"
}

wait_for_worktree_setup() {
    local marker="$ROOT/.t3/setup-running"
    if [[ -f "$marker" ]]; then
        local pid
        pid=$(tr -d '[:space:]' < "$marker" || true)
        if [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
            echo "Waiting for worktree setup (PID $pid)..."
            for _ in $(seq 1 180); do
                [[ -f "$marker" ]] || break
                kill -0 "$pid" 2>/dev/null || break
                sleep 1
            done
            if [[ -f "$marker" ]] && kill -0 "$pid" 2>/dev/null; then
                echo "ERROR: worktree setup (PID $pid) still running after 180s; refusing to race uv" >&2
                return 1
            fi
        fi
    fi
    if [[ -f "$ROOT/.t3/setup-failed" ]]; then
        echo "ERROR: .t3/setup-failed exists:" >&2
        cat "$ROOT/.t3/setup-failed" >&2
        return 1
    fi
}

audit_wheel_record() {
    python3 - <<'PY'
import base64, csv, hashlib, io, zipfile
from pathlib import Path
wheels = list(Path("dist").glob("transcribe_filter-*.whl"))
assert len(wheels) == 1, f"expected 1 wheel, got {wheels}"
wheel = wheels[0]
disallowed = ("tests/", "probes/", ".audit/", "workers/", "skill/")
with zipfile.ZipFile(wheel) as zf:
    names = zf.namelist()
    bad_zip = [n for n in names if n.startswith(disallowed)]
    assert not bad_zip, f"unexpected files in wheel archive: {bad_zip}"
    records = [n for n in names if n.endswith(".dist-info/RECORD")]
    assert len(records) == 1, f"expected 1 RECORD entry, got {records}"
    record_name = records[0]
    rows = [row for row in csv.reader(io.StringIO(zf.read(record_name).decode("utf-8"))) if row]
    recorded = [row[0] for row in rows]
    bad_rec = [n for n in recorded if n.startswith(disallowed)]
    assert not bad_rec, f"unexpected files in wheel RECORD: {bad_rec}"
    files = {n for n in names if not n.endswith("/")}
    assert set(recorded) == files, (
        f"wheel RECORD/archive mismatch: extra_zip={files - set(recorded)}, extra_rec={set(recorded) - files}"
    )
    for path, digest, size in rows:
        if path == record_name:
            assert digest == "" and size == "", f"unexpected RECORD self-entry: {(path, digest, size)}"
            continue
        data = zf.read(path)
        expected = (
            "sha256="
            + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        )
        assert digest == expected, f"RECORD hash mismatch for {path}: {digest} != {expected}"
        assert size == str(len(data)), f"RECORD size mismatch for {path}: {size} != {len(data)}"
print(f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel}")
PY
}

build_and_audit_wheel_only() {
    uv build --wheel
    audit_wheel_record
    scripts/warm-wheel
}

run_static() {
    local wheel_mode="${1:-none}"
    local log_dir
    log_dir=$(mktemp -d "${VERIFY_RUN_TMP:-${TMPDIR:-/tmp}}/static-XXXXXX")

    if [[ "$wheel_mode" == "build" ]]; then
        rm -rf dist
    fi

    local -a names=()
    local -a pids=()
    local -a logs=()

    launch_check() {
        local name="$1"
        shift
        local idx="${#names[@]}"
        local logfile="$log_dir/${idx}-${name}.log"
        names+=("$name")
        logs+=("$logfile")
        ( set -euo pipefail; "$@" ) >"$logfile" 2>&1 &
        pids+=("$!")
    }

    launch_check "uv-lock-root" uv lock --check
    launch_check "uv-lock-ocr" uv lock --check --project workers/ocr
    launch_check "uv-lock-speech" uv lock --check --project workers/speech
    launch_check "ruff-format" .venv/bin/ruff format --check .
    launch_check "ruff-check" .venv/bin/ruff check .
    launch_check "ty" .venv/bin/ty check --error-on-warning
    launch_check "suppressions" .venv/bin/python scripts/check-suppressions.py

    if [[ "$wheel_mode" == "build" ]]; then
        launch_check "wheel-build" build_and_audit_wheel_only
    elif [[ "$wheel_mode" == "audit" ]]; then
        launch_check "wheel-audit" audit_wheel_record
    fi

    local failed=0 i rc
    for i in "${!pids[@]}"; do
        rc=0
        wait "${pids[$i]}" || rc=$?
        if [[ "$rc" -ne 0 ]]; then
            echo "ERROR: check '${names[$i]}' failed (exit $rc):" >&2
            cat "${logs[$i]}" >&2
            failed=1
        else
            cat "${logs[$i]}"
        fi
    done

    rm -rf -- "$log_dir"
    return "$failed"
}

run_isolated_suite() {
    local junit="$1"
    local run_mutants="$2"
    shift 2
    if [[ "${1:-}" == "--" ]]; then
        shift
    fi

    local marker
    marker=$(mktemp "${VERIFY_RUN_TMP:-${TMPDIR:-/tmp}}/unshare-marker-XXXXXX")
    rm -f -- "$marker"

    local rc=0
    unshare -Urn bash -euo pipefail -c '
marker="$1"
junit="$2"
run_mutants="$3"
shm_tmp="$4"
shift 4

ip link set lo up
: > "$marker"

.venv/bin/python - <<"PY"
import socket
s = socket.socket()
s.settimeout(1.0)
rc = s.connect_ex(("1.1.1.1", 443))
s.close()
assert rc != 0, f"expected outbound blocked, got rc={rc}"
print("OUTBOUND_BLOCKED_OK")
PY

export UV_OFFLINE=1
.venv/bin/pytest "$@"

if [[ -n "$junit" ]]; then
    .venv/bin/python - "$junit" <<"PY"
import sys, xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
suite = root if root.tag == "testsuite" else root.find("testsuite")
assert suite is not None, "missing testsuite"
tests = int(suite.attrib["tests"])
skipped = int(suite.attrib["skipped"])
failures = int(suite.attrib["failures"])
errors = int(suite.attrib["errors"])
print(f"junit {sys.argv[1]}: tests={tests} skipped={skipped} failures={failures} errors={errors}")
assert tests > 0 and skipped == 0 and failures == 0 and errors == 0
PY
fi

if [[ "$run_mutants" -eq 1 ]]; then
    if [[ -n "$shm_tmp" && -d "$shm_tmp" ]]; then
        chmod -R u+rwx -- "$shm_tmp/pytest" 2>/dev/null || true
        rm -rf -- "$shm_tmp/pytest" "$shm_tmp"/.coverage*
    fi
    .venv/bin/python scripts/check_mutants.py
fi
' _ "$marker" "$junit" "$run_mutants" "$SHM_TMP" "$@" || rc=$?

    if [[ "$rc" -ne 0 && ! -e "$marker" ]]; then
        echo "ERROR: unprivileged unshare -Urn is unavailable; cannot prove offline isolation" >&2
    fi
    rm -f -- "$marker"
    return "$rc"
}

run_doctor() {
    local status=0
    echo "=== Transcribe Verification Doctor ==="
    echo "repo: $ROOT"
    print_git_state

    for cmd in uv python3 git ffmpeg ffprobe jq rg; do
        if command -v "$cmd" >/dev/null 2>&1; then
            echo "ok: $cmd -> $(command -v "$cmd")"
        else
            echo "MISSING: $cmd" >&2
            status=1
        fi
    done

    if [[ -x "$ROOT/.venv/bin/pytest" ]]; then
        echo "ok: .venv ready"
    else
        echo "MISSING: .venv (run uv sync --locked --extra host)" >&2
        status=1
    fi

    if unshare -Urn bash -c 'ip link set lo up' >/dev/null 2>&1; then
        echo "ok: unshare -Urn with lo up"
    else
        echo "MISSING: unprivileged unshare -Urn" >&2
        status=1
    fi

    for lock_target in "." "workers/ocr" "workers/speech"; do
        if [[ "$lock_target" == "." ]]; then
            if uv lock --check >/dev/null 2>&1; then
                echo "ok: uv.lock current"
            else
                echo "DRIFT: uv.lock out of date" >&2
                status=1
            fi
        else
            if uv lock --check --project "$lock_target" >/dev/null 2>&1; then
                echo "ok: $lock_target/uv.lock current"
            else
                echo "DRIFT: $lock_target/uv.lock out of date" >&2
                status=1
            fi
        fi
    done

    if [[ -f "$ROOT/.t3/setup-running" ]]; then
        echo "notice: .t3/setup-running present (PID $(cat "$ROOT/.t3/setup-running"))"
    elif [[ -f "$ROOT/.t3/setup-failed" ]]; then
        echo "WARNING: .t3/setup-failed present" >&2
    fi

    local wheels=(dist/transcribe_filter-*.whl)
    if [[ -e "${wheels[0]}" ]]; then
        if audit_wheel_record; then
            echo "ok: wheel RECORD clean"
        else
            echo "BAD: wheel RECORD audit failed" >&2
            status=1
        fi
    else
        echo "notice: no wheel in dist/ (run uv build --wheel)"
        if [[ $REQUIRE_WHEEL -eq 1 ]]; then
            status=1
        fi
    fi

    return "$status"
}

append_unique_path() {
    local p="$1" existing
    for existing in ${FEATURE_PATHS[@]+"${FEATURE_PATHS[@]}"}; do
        if [[ "$existing" == "$p" ]]; then
            return 0
        fi
    done
    FEATURE_PATHS+=("$p")
}

collect_feature_targets() {
    FEATURE_PATHS=()
    FEATURE_RUN_MUTANTS=$EXTENDED
    local feat p
    for feat in "${FEATURES[@]}"; do
        case "$feat" in
            billing-and-policy)
                for p in \
                    tests/unit/test_billing.py \
                    tests/unit/test_config.py \
                    tests/integration/test_provider.py \
                    tests/system/test_installed.py; do
                    append_unique_path "$p"
                done
                ;;
            cache-and-dedup)
                for p in \
                    tests/unit/test_model.py \
                    tests/integration/test_coordinator.py \
                    tests/integration/test_histories.py \
                    tests/integration/test_races.py \
                    tests/integration/test_schedules.py \
                    tests/system/test_installed.py; do
                    append_unique_path "$p"
                done
                ;;
            wire-and-clients)
                for p in \
                    tests/unit/test_cli.py \
                    tests/unit/test_config.py \
                    tests/integration/test_transport.py \
                    tests/system/test_installed.py; do
                    append_unique_path "$p"
                done
                ;;
            media-and-rendering)
                for p in \
                    tests/unit/test_render.py \
                    tests/integration/test_media.py \
                    tests/eval/test_quality_replay.py; do
                    append_unique_path "$p"
                done
                ;;
            provider-and-workers)
                for p in \
                    tests/unit/test_contracts.py \
                    tests/integration/test_worker_contracts.py \
                    tests/integration/test_provider.py \
                    tests/integration/test_workers.py \
                    tests/integration/test_deploy.py; do
                    append_unique_path "$p"
                done
                ;;
            eval-and-mutants)
                append_unique_path tests/eval/test_quality_replay.py
                FEATURE_RUN_MUTANTS=1
                ;;
        esac
    done
}

run_feature() {
    validate_pytest_workers
    wait_for_worktree_setup
    resolve_pytest_xdist_args
    local feat_display feat_label wheel_mode
    feat_display=$(IFS=,; echo "${FEATURES[*]}")
    feat_label=$(IFS=+; echo "${FEATURES[*]}")
    collect_feature_targets
    resolve_evidence_dir "$feat_label"
    setup_verify_tmp
    local log="$EVIDENCE_DIR/run.log"
    local junit="$EVIDENCE_DIR/junit.xml"
    if [[ $NO_BUILD -eq 0 ]]; then
        wheel_mode="build"
    else
        wheel_mode="audit"
    fi
    {
        echo "=== Feature verification: $feat_display ==="
        print_git_state
        print_runtime_config
        run_static "$wheel_mode"
        run_isolated_suite "$junit" "$FEATURE_RUN_MUTANTS" -- \
            --no-cov \
            ${PYTEST_TMP_ARGS[@]+"${PYTEST_TMP_ARGS[@]}"} \
            ${PYTEST_XDIST_ARGS[@]+"${PYTEST_XDIST_ARGS[@]}"} \
            --junitxml="$junit" \
            "${FEATURE_PATHS[@]}"
    } 2>&1 | tee "$log"
    echo "Proof saved in $EVIDENCE_DIR"
}

case "$MODE" in
    doctor)
        run_doctor
        ;;
    fast)
        wait_for_worktree_setup
        setup_verify_tmp
        run_static "none"
        run_isolated_suite "" 0 -- \
            --no-cov \
            ${PYTEST_TMP_ARGS[@]+"${PYTEST_TMP_ARGS[@]}"} \
            tests/unit tests/eval -q
        ;;
    full)
        validate_pytest_workers
        wait_for_worktree_setup
        resolve_pytest_xdist_args
        resolve_evidence_dir "full"
        setup_verify_tmp
        {
            print_git_state
            print_runtime_config
            run_static "build"
            run_isolated_suite "$EVIDENCE_DIR/junit.xml" 0 -- \
                --no-cov \
                ${PYTEST_TMP_ARGS[@]+"${PYTEST_TMP_ARGS[@]}"} \
                ${PYTEST_XDIST_ARGS[@]+"${PYTEST_XDIST_ARGS[@]}"} \
                --junitxml="$EVIDENCE_DIR/junit.xml"
        } 2>&1 | tee "$EVIDENCE_DIR/run.log"
        echo "Proof saved in $EVIDENCE_DIR"
        ;;
    extended)
        validate_pytest_workers
        wait_for_worktree_setup
        resolve_pytest_xdist_args
        resolve_evidence_dir "extended"
        setup_verify_tmp
        {
            print_git_state
            print_runtime_config
            run_static "build"
            run_isolated_suite "$EVIDENCE_DIR/junit.xml" 1 -- \
                --cov=transcribe --cov-report=term-missing \
                ${PYTEST_TMP_ARGS[@]+"${PYTEST_TMP_ARGS[@]}"} \
                ${PYTEST_XDIST_ARGS[@]+"${PYTEST_XDIST_ARGS[@]}"} \
                --junitxml="$EVIDENCE_DIR/junit.xml"
        } 2>&1 | tee "$EVIDENCE_DIR/run.log"
        echo "Proof saved in $EVIDENCE_DIR"
        ;;
    feature)
        run_feature
        ;;
esac
