#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$ROOT"

usage() {
    cat <<'EOF'
Usage: verify.sh [--doctor | --fast | --full | --extended | --feature <id>... | --features <id1,id2,...>] [options]

Modes (choose exactly one):
  --doctor                  Read-only preflight of tools, lockfiles, wheel SHA-256, and unshare -Urn
  --fast                    Offline lock checks, ruff, ty --error-on-warning, suppression guard, unit + eval tests
  --full                    Fast checks + wheel build/audit + full offline pytest inside unshare -Urn (0 skips)
  --extended                Full CI parity: --full + branch/subprocess coverage + 14-mutant standing gate
  --feature <id>            Run mapped verification for a feature map entry (repeatable)
  --features <id1,id2,...>  Run deduplicated union verification for comma-separated feature map entries

Options:
  --extended                With --feature/--features, also run the 14-mutant gate (when applicable)
  --no-build                With --feature/--features, reuse existing dist/transcribe_filter-*.whl instead of rebuilding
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
FEATURES=()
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

enter_feature_mode() {
    local flag="$1"
    if [[ -n "$MODE" && "$MODE" != "feature" ]]; then
        echo "ERROR: conflicting modes --$MODE and $flag (choose one)" >&2
        exit 2
    fi
    MODE="feature"
}

add_feature_id() {
    local feat="$1"
    if [[ -z "$feat" ]] || ! is_valid_feature "$feat"; then
        echo "ERROR: unknown feature ID: ${feat:-<empty>}" >&2
        usage >&2
        exit 2
    fi
    local existing
    for existing in "${FEATURES[@]+"${FEATURES[@]}"}"; do
        if [[ "$existing" == "$feat" ]]; then
            return 0
        fi
    done
    FEATURES+=("$feat")
}

add_features_csv() {
    local raw="$1"
    if [[ -z "$raw" || "$raw" == ,* || "$raw" == *, || "$raw" == *,,* ]]; then
        echo "ERROR: invalid --features list: ${raw:-<empty>}" >&2
        usage >&2
        exit 2
    fi
    local item
    local -a parts=()
    IFS=',' read -ra parts <<< "$raw"
    for item in "${parts[@]}"; do
        add_feature_id "$item"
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
            enter_feature_mode "--feature"
            add_feature_id "$1"
            ;;
        --feature=*)
            enter_feature_mode "--feature"
            add_feature_id "${1#*=}"
            ;;
        --features)
            shift
            [[ $# -gt 0 ]] || { echo "ERROR: --features requires a comma-separated list of IDs" >&2; exit 2; }
            enter_feature_mode "--features"
            add_features_csv "$1"
            ;;
        --features=*)
            enter_feature_mode "--features"
            add_features_csv "${1#*=}"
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
    echo "ERROR: --extended can only be used standalone or with --feature/--features (got --$MODE --extended)" >&2
    exit 2
fi

if [[ $NO_BUILD -eq 1 && "$MODE" != "feature" ]]; then
    echo "ERROR: --no-build is only valid with --feature/--features" >&2
    exit 2
fi
if [[ $REQUIRE_WHEEL -eq 1 && "$MODE" != "doctor" ]]; then
    echo "ERROR: --require-wheel is only valid with --doctor" >&2
    exit 2
fi
if [[ -n "$EVIDENCE_DIR" && ( "$MODE" == "fast" || "$MODE" == "doctor" ) ]]; then
    echo "ERROR: --evidence-dir is only valid with --full, --extended, or --feature/--features" >&2
    exit 2
fi

make_fast_temp_dir() {
    local prefix="$1"
    if [[ -d /dev/shm && -w /dev/shm ]]; then
        mktemp -d "/dev/shm/${prefix}.XXXXXX"
    else
        mktemp -d "${TMPDIR:-/tmp}/${prefix}.XXXXXX"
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

CHECK_JUNIT_PY='
import sys, xml.etree.ElementTree as ET

assert len(sys.argv) >= 2, "expected at least one JUnit XML path"
total_tests = total_skipped = total_failures = total_errors = 0
for path in sys.argv[1:]:
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    assert suite is not None, f"missing testsuite in {path}"
    tests = int(suite.attrib["tests"])
    skipped = int(suite.attrib["skipped"])
    failures = int(suite.attrib["failures"])
    errors = int(suite.attrib["errors"])
    print(f"junit {path}: tests={tests} skipped={skipped} failures={failures} errors={errors}")
    assert tests > 0 and skipped == 0 and failures == 0 and errors == 0
    total_tests += tests
    total_skipped += skipped
    total_failures += failures
    total_errors += errors
if len(sys.argv) > 2:
    print(
        f"junit total: tests={total_tests} skipped={total_skipped} "
        f"failures={total_failures} errors={total_errors}"
    )
'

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
}

run_static() {
    (
        tmp=$(make_fast_temp_dir "transcribe-static")
        pids=()
        names=()
        logs=()
        cleanup_static() {
            local p
            for p in "${pids[@]+"${pids[@]}"}"; do
                [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
            done
            rm -rf "$tmp"
        }
        trap cleanup_static EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM

        launch_static() {
            local name="$1"
            shift
            local log="$tmp/${name}.log"
            "$@" >"$log" 2>&1 &
            names+=("$name")
            pids+=("$!")
            logs+=("$log")
        }

        launch_static "uv-lock-root" uv lock --check --offline
        launch_static "uv-lock-ocr" uv lock --check --offline --project workers/ocr
        launch_static "uv-lock-speech" uv lock --check --offline --project workers/speech
        launch_static "ruff-format" .venv/bin/ruff format --check --no-cache .
        launch_static "ruff-check" .venv/bin/ruff check .
        launch_static "ty-check" .venv/bin/ty check --error-on-warning
        launch_static "check-suppressions" .venv/bin/python scripts/check-suppressions.py

        rc=0
        for i in "${!pids[@]}"; do
            job_rc=0
            wait "${pids[$i]}" || job_rc=$?
            pids[$i]=""
            if [[ $job_rc -ne 0 ]]; then
                echo "--- FAILED [${names[$i]}] (exit $job_rc) ---" >&2
                [[ -s "${logs[$i]}" ]] && cat "${logs[$i]}" >&2
                rc=1
            elif [[ -s "${logs[$i]}" ]]; then
                cat "${logs[$i]}"
            fi
        done
        exit "$rc"
    )
}

warm_uv_pip_cache() {
    (
        tmp=$(make_fast_temp_dir "transcribe-warm")
        trap 'rm -rf "$tmp"' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM

        wheels=(dist/transcribe_filter-*.whl)
        if [[ ${#wheels[@]} -ne 1 || ! -f "${wheels[0]}" ]]; then
            echo "ERROR: expected 1 wheel in dist/ before warming uv cache, got: ${wheels[*]}" >&2
            exit 1
        fi
        wheel="${wheels[0]}"

        uv export -q --offline --locked --no-dev --extra host \
            --no-emit-project --no-hashes -o "$tmp/constraints.txt" >/dev/null

        if uv pip install --offline --dry-run --reinstall \
            --python .venv/bin/python -c "$tmp/constraints.txt" \
            "${wheel}[host]" >/dev/null 2>&1; then
            exit 0
        fi

        echo "Warming uv offline metadata cache for installed-wheel tests..."
        uv pip install --dry-run --reinstall \
            --python .venv/bin/python -c "$tmp/constraints.txt" \
            "${wheel}[host]" >/dev/null

        if ! uv pip install --offline --dry-run --reinstall \
            --python .venv/bin/python -c "$tmp/constraints.txt" \
            "${wheel}[host]" >/dev/null 2>&1; then
            scripts/warm-wheel
        fi
    )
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

run_isolated_suite() {
    local with_cov="$1"
    local system_target="$2"
    local run_mutants="$3"
    shift 3
    local core_tests=("$@")

    if [[ -n "$system_target" ]]; then
        warm_uv_pip_cache
    fi

    if ! unshare -Urn bash -c 'ip link set lo up' >/dev/null 2>&1; then
        echo "ERROR: unprivileged unshare -Urn is unavailable; cannot prove offline isolation" >&2
        return 1
    fi

    (
        work_tmp=$(make_fast_temp_dir "transcribe-verify")
        basetemp_dir=$(mktemp -d "${TMPDIR:-/tmp}/transcribe-pytest.XXXXXX")
        trap 'rm -rf "$work_tmp" "$basetemp_dir"' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM

        export CHECK_JUNIT_PY

        unshare -Urn bash -euo pipefail -c '
            with_cov="$1"
            system_target="$2"
            run_mutants="$3"
            evidence_dir="$4"
            work_tmp="$5"
            basetemp_dir="$6"
            shift 6
            core_tests=("$@")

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
            export UV_OFFLINE=1

            pid_a=""
            pid_b=""
            cleanup_isolated_children() {
                local p
                for p in "$pid_a" "$pid_b"; do
                    [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
                done
            }
            trap cleanup_isolated_children EXIT
            trap "exit 130" INT
            trap "exit 143" TERM

            junit_files=()
            if [[ -n "$system_target" && ${#core_tests[@]} -gt 0 ]]; then
                if [[ "$with_cov" -eq 1 ]]; then
                    mkdir -p "$work_tmp/cov"
                    junit_a="$evidence_dir/junit-cov.xml"
                    COVERAGE_FILE="$work_tmp/cov/.coverage" .venv/bin/pytest \
                        --cov=transcribe --cov-report=term-missing \
                        --junitxml="$junit_a" \
                        -o "cache_dir=$work_tmp/cache-a" \
                        --basetemp="$basetemp_dir/core" \
                        "${core_tests[@]}" >"$work_tmp/pass-a.log" 2>&1 &
                    pid_a=$!
                    cov_label=" with coverage"
                else
                    junit_a="$evidence_dir/junit-core.xml"
                    env -u COVERAGE_FILE -u COVERAGE_PROCESS_START .venv/bin/pytest \
                        -p no:cov \
                        --junitxml="$junit_a" \
                        -o "cache_dir=$work_tmp/cache-a" \
                        --basetemp="$basetemp_dir/core" \
                        "${core_tests[@]}" >"$work_tmp/pass-a.log" 2>&1 &
                    pid_a=$!
                    cov_label=""
                fi

                junit_b="$evidence_dir/junit-system.xml"
                env -u COVERAGE_FILE -u COVERAGE_PROCESS_START .venv/bin/pytest \
                    -p no:cov \
                    --junitxml="$junit_b" \
                    -o "cache_dir=$work_tmp/cache-b" \
                    --basetemp="$basetemp_dir/system" \
                    "$system_target" >"$work_tmp/pass-b.log" 2>&1 &
                pid_b=$!

                rc_a=0
                wait "$pid_a" || rc_a=$?
                pid_a=""
                rc_b=0
                wait "$pid_b" || rc_b=$?
                pid_b=""

                echo "=== Pass A (core pytest${cov_label}) [exit $rc_a] ==="
                cat "$work_tmp/pass-a.log"
                echo "=== Pass B (installed-wheel system pytest, -p no:cov) [exit $rc_b] ==="
                cat "$work_tmp/pass-b.log"

                if [[ $rc_a -ne 0 || $rc_b -ne 0 ]]; then
                    exit 1
                fi
                junit_files=("$junit_a" "$junit_b")
            elif [[ ${#core_tests[@]} -gt 0 ]]; then
                junit_a="$evidence_dir/junit.xml"
                if [[ "$with_cov" -eq 1 ]]; then
                    mkdir -p "$work_tmp/cov"
                    COVERAGE_FILE="$work_tmp/cov/.coverage" .venv/bin/pytest \
                        --cov=transcribe --cov-report=term-missing \
                        --junitxml="$junit_a" \
                        -o "cache_dir=$work_tmp/cache-a" \
                        --basetemp="$basetemp_dir/core" \
                        "${core_tests[@]}"
                else
                    env -u COVERAGE_FILE -u COVERAGE_PROCESS_START .venv/bin/pytest \
                        -p no:cov \
                        --junitxml="$junit_a" \
                        -o "cache_dir=$work_tmp/cache-a" \
                        --basetemp="$basetemp_dir/core" \
                        "${core_tests[@]}"
                fi
                junit_files=("$junit_a")
            elif [[ -n "$system_target" ]]; then
                junit_b="$evidence_dir/junit-system.xml"
                env -u COVERAGE_FILE -u COVERAGE_PROCESS_START .venv/bin/pytest \
                    -p no:cov \
                    --junitxml="$junit_b" \
                    -o "cache_dir=$work_tmp/cache-b" \
                    --basetemp="$basetemp_dir/system" \
                    "$system_target"
                junit_files=("$junit_b")
            fi

            .venv/bin/python -c "$CHECK_JUNIT_PY" "${junit_files[@]}"

            if [[ "$run_mutants" -eq 1 ]]; then
                echo "=== Standing 14-mutant gate ==="
                env -u COVERAGE_FILE -u COVERAGE_PROCESS_START .venv/bin/python scripts/check_mutants.py
            fi
        ' _ "$with_cov" "$system_target" "$run_mutants" "$EVIDENCE_DIR" "$work_tmp" "$basetemp_dir" "${core_tests[@]+"${core_tests[@]}"}"
    )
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
            if uv lock --check --offline >/dev/null 2>&1; then
                echo "ok: uv.lock current"
            else
                echo "DRIFT: uv.lock out of date" >&2
                status=1
            fi
        else
            if uv lock --check --offline --project "$lock_target" >/dev/null 2>&1; then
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

run_features() {
    local label
    if [[ ${#FEATURES[@]} -eq 1 ]]; then
        label="${FEATURES[0]}"
    else
        label=$(IFS=+; echo "${FEATURES[*]}")
    fi
    resolve_evidence_dir "$label"
    local log="$EVIDENCE_DIR/run.log"

    local core_tests=()
    local system_target=""
    local run_mutants="$EXTENDED"

    add_core_test() {
        local p="$1"
        local existing
        for existing in "${core_tests[@]+"${core_tests[@]}"}"; do
            if [[ "$existing" == "$p" ]]; then
                return 0
            fi
        done
        core_tests+=("$p")
    }

    local feat
    for feat in "${FEATURES[@]}"; do
        case "$feat" in
            billing-and-policy)
                add_core_test tests/unit/test_billing.py
                add_core_test tests/unit/test_config.py
                add_core_test tests/integration/test_provider.py
                system_target="tests/system/test_installed.py"
                ;;
            cache-and-dedup)
                add_core_test tests/unit/test_model.py
                add_core_test tests/integration/test_coordinator.py
                add_core_test tests/integration/test_histories.py
                add_core_test tests/integration/test_races.py
                add_core_test tests/integration/test_schedules.py
                system_target="tests/system/test_installed.py"
                ;;
            wire-and-clients)
                add_core_test tests/unit/test_cli.py
                add_core_test tests/unit/test_config.py
                add_core_test tests/integration/test_transport.py
                system_target="tests/system/test_installed.py"
                ;;
            media-and-rendering)
                add_core_test tests/unit/test_render.py
                add_core_test tests/integration/test_media.py
                add_core_test tests/eval/test_quality_replay.py
                ;;
            provider-and-workers)
                add_core_test tests/unit/test_contracts.py
                add_core_test tests/integration/test_worker_contracts.py
                add_core_test tests/integration/test_provider.py
                add_core_test tests/integration/test_workers.py
                add_core_test tests/integration/test_deploy.py
                ;;
            eval-and-mutants)
                add_core_test tests/eval/test_quality_replay.py
                run_mutants=1
                ;;
        esac
    done

    {
        echo "=== Feature verification: ${FEATURES[*]} ==="
        print_git_state
        wait_for_worktree_setup
        run_static
        if [[ $NO_BUILD -eq 0 ]]; then
            build_and_audit_wheel
        else
            audit_wheel_record
        fi
        run_isolated_suite 0 "$system_target" "$run_mutants" "${core_tests[@]+"${core_tests[@]}"}"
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
        run_isolated env -u COVERAGE_FILE -u COVERAGE_PROCESS_START .venv/bin/pytest -p no:cov tests/unit tests/eval -q
        ;;
    full)
        resolve_evidence_dir "full"
        {
            print_git_state
            wait_for_worktree_setup
            run_static
            build_and_audit_wheel
            run_isolated_suite 0 "tests/system" 0 tests/unit tests/integration tests/eval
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
            run_isolated_suite 1 "tests/system" 1 tests/unit tests/integration tests/eval
        } 2>&1 | tee "$EVIDENCE_DIR/run.log"
        echo "Proof saved in $EVIDENCE_DIR"
        ;;
    feature)
        run_features
        ;;
esac
