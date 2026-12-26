#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$ROOT"

usage() {
    cat <<'EOF'
Usage: verify.sh [--doctor | --fast | --full | --extended | --feature <id>] [options]

Modes (choose exactly one):
  --doctor                  Read-only preflight of tools, lockfiles, wheel SHA-256, and unshare -Urn
  --fast                    Lock checks, ruff, ty --error-on-warning, suppression guard, unit + eval tests
  --full                    Fast checks + wheel build/audit + full offline pytest inside unshare -Urn (0 skips)
  --extended                Full CI parity: --full + branch/subprocess coverage + 14-mutant standing gate
  --feature <id>            Run mapped verification for one feature map entry

Options:
  --extended                With --feature, also run the 14-mutant gate (when applicable) and full isolation
  --no-build                With --feature, reuse existing dist/transcribe_filter-*.whl instead of rebuilding
  --require-wheel           With --doctor, fail if dist/transcribe_filter-*.whl is missing
  --evidence-dir <path>     Directory for proof logs/JUnit/summary (default: .audit/proof-<mode>-<ts>)
  -h, --help                Show this help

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
FEATURE=""
EXTENDED=0
NO_BUILD=0
REQUIRE_WHEEL=0
EVIDENCE_DIR=""

set_mode() {
    local next="$1"
    if [[ -n "$MODE" ]]; then
        echo "ERROR: conflicting modes --$MODE and --$next (choose one)" >&2
        exit 2
    fi
    MODE="$next"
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
            if ! is_valid_feature "$1"; then
                echo "ERROR: unknown feature ID: $1" >&2
                usage >&2
                exit 2
            fi
            set_mode "feature"
            FEATURE="$1"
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

check_junit() {
    local xml="$1"
    .venv/bin/python - "$xml" <<'PY'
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

build_and_audit_wheel() {
    rm -rf dist
    uv build --wheel
    audit_wheel_record
    scripts/warm-wheel
}

run_static() {
    uv lock --check
    uv lock --check --project workers/ocr
    uv lock --check --project workers/speech
    .venv/bin/ruff format --check .
    .venv/bin/ruff check .
    .venv/bin/ty check --error-on-warning
    .venv/bin/python scripts/check-suppressions.py
}

run_isolated() {
    if ! unshare -Urn bash -c 'ip link set lo up' >/dev/null 2>&1; then
        echo "ERROR: unprivileged unshare -Urn is unavailable; cannot prove offline isolation" >&2
        return 1
    fi
    unshare -Urn bash -euo pipefail -c '
        ip link set lo up
        .venv/bin/python - <<"PY"
import socket
s = socket.socket()
s.settimeout(1.0)
rc = s.connect_ex(("1.1.1.1", 443))
s.close()
assert rc != 0, f"expected outbound blocked, got rc={rc}"
print("OUTBOUND_BLOCKED_OK")
PY
        UV_OFFLINE=1 "$@"
    ' _ "$@"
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

run_feature() {
    local feat="$1"
    resolve_evidence_dir "$feat"
    local log="$EVIDENCE_DIR/run.log"
    local junit="$EVIDENCE_DIR/junit.xml"
    {
        echo "=== Feature verification: $feat ==="
        print_git_state
        wait_for_worktree_setup
        run_static
        if [[ $NO_BUILD -eq 0 ]]; then
            build_and_audit_wheel
        else
            audit_wheel_record
        fi
        case "$feat" in
            billing-and-policy)
                run_isolated .venv/bin/pytest --no-cov --junitxml="$junit" \
                    tests/unit/test_billing.py tests/unit/test_config.py \
                    tests/integration/test_provider.py tests/system/test_installed.py
                ;;
            cache-and-dedup)
                run_isolated .venv/bin/pytest --no-cov --junitxml="$junit" \
                    tests/unit/test_model.py tests/integration/test_coordinator.py \
                    tests/integration/test_histories.py tests/integration/test_races.py \
                    tests/integration/test_schedules.py tests/system/test_installed.py
                ;;
            wire-and-clients)
                run_isolated .venv/bin/pytest --no-cov --junitxml="$junit" \
                    tests/unit/test_cli.py tests/unit/test_config.py \
                    tests/integration/test_transport.py tests/system/test_installed.py
                ;;
            media-and-rendering)
                run_isolated .venv/bin/pytest --no-cov --junitxml="$junit" \
                    tests/unit/test_render.py tests/integration/test_media.py \
                    tests/eval/test_quality_replay.py
                ;;
            provider-and-workers)
                run_isolated .venv/bin/pytest --no-cov --junitxml="$junit" \
                    tests/unit/test_contracts.py tests/integration/test_worker_contracts.py \
                    tests/integration/test_provider.py tests/integration/test_workers.py \
                    tests/integration/test_deploy.py
                ;;
            eval-and-mutants)
                run_isolated .venv/bin/pytest --no-cov --junitxml="$junit" \
                    tests/eval/test_quality_replay.py
                run_isolated .venv/bin/python scripts/check_mutants.py
                ;;
        esac
        check_junit "$junit"
        if [[ $EXTENDED -eq 1 && "$feat" != "eval-and-mutants" ]]; then
            run_isolated .venv/bin/python scripts/check_mutants.py
        fi
    } 2>&1 | tee "$log"
    echo "Proof saved in $EVIDENCE_DIR"
}

case "$MODE" in
    doctor)
        run_doctor
        ;;
    fast)
        wait_for_worktree_setup
        run_static
        run_isolated .venv/bin/pytest --no-cov tests/unit tests/eval -q
        ;;
    full)
        resolve_evidence_dir "full"
        {
            print_git_state
            wait_for_worktree_setup
            run_static
            build_and_audit_wheel
            run_isolated .venv/bin/pytest --no-cov --junitxml="$EVIDENCE_DIR/junit.xml"
            check_junit "$EVIDENCE_DIR/junit.xml"
        } 2>&1 | tee "$EVIDENCE_DIR/run.log"
        echo "Proof saved in $EVIDENCE_DIR"
        ;;
    extended)
        resolve_evidence_dir "extended"
        {
            print_git_state
            wait_for_worktree_setup
            run_static
            build_and_audit_wheel
            run_isolated .venv/bin/pytest --cov=transcribe --cov-report=term-missing --junitxml="$EVIDENCE_DIR/junit.xml"
            check_junit "$EVIDENCE_DIR/junit.xml"
            run_isolated .venv/bin/python scripts/check_mutants.py
        } 2>&1 | tee "$EVIDENCE_DIR/run.log"
        echo "Proof saved in $EVIDENCE_DIR"
        ;;
    feature)
        run_feature "$FEATURE"
        ;;
esac
