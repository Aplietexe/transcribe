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
  --full                    Static checks + wheel build/audit + full offline pytest inside unshare -Urn (0 skips)
  --extended                Full CI parity: --full + branch/subprocess coverage + 14-mutant standing gate
  --feature <id>            Run mapped verification for one feature map entry

Options:
  --extended                With --feature, also run the 14-mutant gate
  --no-build                With --feature, reuse existing dist/transcribe_filter-*.whl instead of rebuilding
  --require-wheel           With --doctor, fail if dist/transcribe_filter-*.whl is missing
  --evidence-dir <path>     Directory for proof logs and JUnit XML (default: .audit/proof-<mode>-<ts>)
  -h, --help                Show this help

Feature IDs:
  billing-and-policy | cache-and-dedup | wire-and-clients | media-and-rendering | provider-and-workers | eval-and-mutants
EOF
}

declare -A FEATURE_TESTS=(
    [billing-and-policy]="tests/unit/test_billing.py tests/unit/test_config.py tests/integration/test_provider.py tests/system/test_installed.py"
    [cache-and-dedup]="tests/unit/test_model.py tests/integration/test_coordinator.py tests/integration/test_histories.py tests/integration/test_races.py tests/integration/test_schedules.py tests/system/test_installed.py"
    [wire-and-clients]="tests/unit/test_cli.py tests/unit/test_config.py tests/integration/test_transport.py tests/system/test_installed.py"
    [media-and-rendering]="tests/unit/test_render.py tests/integration/test_media.py tests/eval/test_quality_replay.py"
    [provider-and-workers]="tests/unit/test_contracts.py tests/integration/test_worker_contracts.py tests/integration/test_provider.py tests/integration/test_workers.py tests/integration/test_deploy.py"
    [eval-and-mutants]="tests/eval/test_quality_replay.py tests/integration/test_verification.py"
)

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
            if [[ ! "$1" =~ ^[a-z-]+$ || -z "${FEATURE_TESTS[$1]+x}" ]]; then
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

wait_for_worktree_setup() {
    local marker="$ROOT/.t3/setup-running"
    if [[ -f "$marker" ]]; then
        local pid
        pid=$(tr -d '[:space:]' < "$marker" || true)
        if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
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

build_and_audit_wheel() {
    if [[ $NO_BUILD -eq 0 ]]; then
        rm -rf dist
        uv build --wheel
    fi
    python3 scripts/verify_gates.py wheel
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
        .venv/bin/python scripts/verify_gates.py offline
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

    if command -v uv >/dev/null 2>&1; then
        local lock_target label lock_out
        for lock_target in "." "workers/ocr" "workers/speech"; do
            label="uv.lock"
            [[ "$lock_target" == "." ]] || label="$lock_target/uv.lock"
            if lock_out=$(uv lock --check --project "$lock_target" 2>&1); then
                echo "ok: $label current"
            else
                echo "DRIFT: $label out of date" >&2
                [[ -n "$lock_out" ]] && printf '%s\n' "$lock_out" >&2
                status=1
            fi
        done
    fi

    if [[ -f "$ROOT/.t3/setup-running" ]]; then
        echo "notice: .t3/setup-running present (PID $(cat "$ROOT/.t3/setup-running"))"
    elif [[ -f "$ROOT/.t3/setup-failed" ]]; then
        echo "WARNING: .t3/setup-failed present" >&2
    fi

    local wheels=(dist/transcribe_filter-*.whl)
    if [[ -e "${wheels[0]}" ]]; then
        if python3 scripts/verify_gates.py wheel; then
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

run_suite() {
    local label="$1"
    local run_mutants="$2"
    shift 2
    local evidence_dir="${EVIDENCE_DIR:-$ROOT/.audit/proof-${label}-$(date +%Y%m%d-%H%M%S)}"
    mkdir -p "$evidence_dir"
    local log="$evidence_dir/run.log"
    local junit="$evidence_dir/junit.xml"
    {
        if [[ "$MODE" == "feature" ]]; then
            echo "=== Feature verification: $label ==="
        fi
        print_git_state
        wait_for_worktree_setup
        run_static
        build_and_audit_wheel
        run_isolated .venv/bin/pytest --junitxml="$junit" "$@"
        .venv/bin/python scripts/verify_gates.py junit "$junit"
        if [[ "$run_mutants" -eq 1 ]]; then
            run_isolated .venv/bin/python scripts/check_mutants.py
        fi
    } 2>&1 | tee "$log"
    echo "Proof saved in $evidence_dir"
}

run_feature() {
    local feat="$1"
    local -a tests=()
    read -r -a tests <<< "${FEATURE_TESTS[$feat]}"
    local run_mutants="$EXTENDED"
    if [[ "$feat" == "eval-and-mutants" ]]; then
        run_mutants=1
    fi
    run_suite "$feat" "$run_mutants" --no-cov "${tests[@]}"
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
        run_suite "full" 0 -n 4 --dist loadfile --no-cov
        ;;
    extended)
        run_suite "extended" 1 -n 4 --dist loadfile --cov=transcribe --cov-report=term-missing
        ;;
    feature)
        run_feature "$FEATURE"
        ;;
esac
