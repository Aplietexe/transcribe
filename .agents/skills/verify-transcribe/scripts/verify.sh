#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)

usage() {
    cat <<'EOF'
Usage: verify.sh [--doctor | --fast | --full | --extended | --feature <id>] [options]

Modes (choose exactly one):
  --doctor                  Read-only preflight of tools, lockfiles, wheel SHA-256, and unshare -Urn
  --fast                    Lock checks, ruff, ty --error-on-warning, suppression guard, unit + eval tests
  --full                    Static checks + wheel build/audit + full offline pytest inside unshare -Urn (0 skips)
  --extended                --full plus branch and subprocess coverage
  --feature <id>            Run mapped verification for one feature map entry

Options:
  --extended                With --feature, expand the run to the full suite with coverage
  --no-build                Reuse a wheel for --feature diagnostics only (no commit proof)
  --require-wheel           With --doctor, fail if dist/transcribe_filter-*.whl is missing
  --evidence-dir <path>     Save reports outside src/ and dist/ (relative to your working directory)
                            Defaults to .audit/proof-<full|extended|id>-<ts> or .audit/diagnostic-<id>-<ts> with --no-build
  -h, --help                Show this help

Feature IDs:
  billing-and-policy | cache-and-dedup | wire-and-clients | media-and-rendering | provider-and-workers | quality-replay
EOF
}

declare -A FEATURE_TESTS=(
    [billing-and-policy]="tests/unit/test_billing.py tests/unit/test_config.py tests/integration/test_provider.py tests/system/test_installed.py"
    [cache-and-dedup]="tests/unit/test_model.py tests/integration/test_coordinator.py tests/integration/test_histories.py tests/integration/test_races.py tests/integration/test_schedules.py tests/system/test_installed.py"
    [wire-and-clients]="tests/unit/test_cli.py tests/unit/test_config.py tests/unit/test_contracts.py tests/integration/test_transport.py tests/integration/test_fleet.py tests/system/test_installed.py"
    [media-and-rendering]="tests/unit/test_render.py tests/integration/test_media.py tests/eval/test_quality_replay.py"
    [provider-and-workers]="tests/unit/test_contracts.py tests/integration/test_worker_contracts.py tests/integration/test_provider.py tests/integration/test_workers.py tests/integration/test_deploy.py"
    [quality-replay]="tests/eval"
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
            [[ -n "${1:-}" ]] || { echo "ERROR: --evidence-dir requires a path" >&2; exit 2; }
            EVIDENCE_DIR="$1"
            [[ "$1" == /* ]] || EVIDENCE_DIR="$PWD/$1"
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [[ $EXTENDED -eq 1 ]]; then
    if [[ -n "$MODE" && "$MODE" != "feature" ]]; then
        echo "ERROR: --extended can only be used standalone or with --feature <id> (got --$MODE --extended)" >&2
        exit 2
    fi
    MODE="extended"
elif [[ -z "$MODE" ]]; then
    usage >&2
    exit 2
fi

if [[ $NO_BUILD -eq 1 && "$MODE" != "feature" ]]; then
    echo "ERROR: --no-build requires --feature <id> without --extended" >&2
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
    .venv/bin/ty check --error-on-warning --python-platform all
    .venv/bin/python scripts/check-suppressions.py
}

run_isolated() {
    unshare -Urn bash -euo pipefail -c '
        ip link set lo up
        .venv/bin/python scripts/verify_gates.py offline
        UV_OFFLINE=1 PYTEST_ADDOPTS= "$@"
    ' _ "$@"
}

run_doctor() {
    local status=0
    echo "=== Transcribe Verification Doctor ==="
    echo "repo: $ROOT"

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

    local wheels=(dist/transcribe_filter-*.whl)
    if [[ -e "${wheels[0]}" ]]; then
        if python3 scripts/verify_gates.py wheel; then
            echo "ok: wheel RECORD clean (existing wheel, source revision unknown)"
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
    shift
    local header kind=proof
    if ((NO_BUILD)); then
        kind=diagnostic
        header="Diagnostic only (--no-build). The reused wheel is unbound to this checkout."
    else
        local head changes
        head=$(git rev-parse HEAD)
        changes=$(git status --porcelain --untracked-files=normal)
        header="head: $head"
        if [[ -n "$changes" ]]; then
            header+=$'\ntree: dirty (NOT clean commit proof)\n'"$changes"
        else
            header+=$'\ntree: clean'
        fi
    fi
    local evidence_dir
    evidence_dir=$(realpath -m -- "${EVIDENCE_DIR:-$ROOT/.audit/$kind-$label-$(date +%Y%m%d-%H%M%S)}")
    if [[ "$evidence_dir/" == "$ROOT/src/"* || "$evidence_dir/" == "$ROOT/dist/"* ]]; then
        echo "ERROR: choose an evidence directory outside src/ and dist/" >&2
        return 2
    fi
    mkdir -p "$evidence_dir"
    local log="$evidence_dir/run.log"
    local junit="$evidence_dir/junit.xml"
    if [[ -e "$junit" || -L "$junit" || -e "$log" ]] || ! (set -o noclobber; : > "$log"); then
        echo "ERROR: choose a writable directory with no prior reports: $evidence_dir" >&2
        return 1
    fi
    {
        echo "=== Verification: $label ==="
        echo "$header"
        run_static
        build_and_audit_wheel
        run_isolated .venv/bin/pytest --junitxml="$junit" "$@"
        .venv/bin/python scripts/verify_gates.py junit "$junit"
    } 2>&1 | tee "$log"
    echo "Results saved in $evidence_dir"
}

cd "$ROOT"
wait_for_worktree_setup
case "$MODE" in
    doctor)
        run_doctor
        ;;
    fast)
        run_static
        run_isolated .venv/bin/pytest --no-cov tests/unit tests/eval -q
        ;;
    full)
        run_suite "full" -n 4 --dist loadfile --no-cov
        ;;
    extended)
        run_suite "extended" -n 4 --dist loadfile --cov=transcribe --cov-report=term-missing
        ;;
    feature)
        read -r -a tests <<< "${FEATURE_TESTS[$FEATURE]}"
        run_suite "$FEATURE" --no-cov "${tests[@]}"
        ;;
esac
