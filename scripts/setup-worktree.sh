#!/usr/bin/env bash
set -euo pipefail

worktree=$(cd "$(dirname "$0")/.." && pwd)
marker_dir="$worktree/.t3"
running_marker="$marker_dir/setup-running"
done_marker="$marker_dir/setup-done"
failed_marker="$marker_dir/setup-failed"
log_file="$marker_dir/setup.log"

mkdir -p "$marker_dir"
rm -f "$done_marker" "$failed_marker" "$log_file"
printf '%s\n' "$$" > "$running_marker"

cancelled=""
child_pid=""
step_tmp=""

on_signal() {
    cancelled="$1"
    if [[ -n "$child_pid" ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
        wait "$child_pid" 2>/dev/null || true
        child_pid=""
    fi
    exit 1
}

on_exit() {
    local status=$?
    trap - EXIT INT TERM HUP
    if [[ -n "$step_tmp" && -f "$step_tmp" ]]; then
        cat "$step_tmp" >> "$log_file" 2>/dev/null || true
        rm -f "$step_tmp"
    fi
    if [[ $status -eq 0 && -z "$cancelled" ]]; then
        : > "$done_marker"
    else
        {
            if [[ -n "$cancelled" ]]; then
                echo "Setup cancelled by SIG${cancelled}."
            else
                echo "Setup exited with code ${status}."
            fi
            if [[ -f "$log_file" ]]; then
                tail -n 30 "$log_file"
            fi
        } > "$failed_marker"
    fi
    rm -f "$running_marker"
}

trap on_exit EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

case "${TRANSCRIBE_SKIP_VENV_SYNC:-0}" in
    ""|0) ;;
    1)
        echo "Skipping .venv sync (TRANSCRIBE_SKIP_VENV_SYNC=1)." | tee -a "$log_file"
        exit 0
        ;;
    *)
        echo "Invalid TRANSCRIBE_SKIP_VENV_SYNC=${TRANSCRIBE_SKIP_VENV_SYNC} (expected 0 or 1)." | tee -a "$log_file" >&2
        exit 2
        ;;
esac

run_step() {
    step_tmp=$(mktemp)
    "$@" >"$step_tmp" 2>&1 &
    child_pid=$!
    local rc=0
    wait "$child_pid" || rc=$?
    child_pid=""
    cat "$step_tmp"
    cat "$step_tmp" >> "$log_file"
    rm -f "$step_tmp"
    step_tmp=""
    return "$rc"
}

for cmd in uv python3 git; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Required tool missing: $cmd" | tee -a "$log_file" >&2
        exit 1
    fi
done

low_prio=()
if command -v nice >/dev/null 2>&1 && nice -n 15 true >/dev/null 2>&1; then
    low_prio+=(nice -n 15)
fi
if command -v ionice >/dev/null 2>&1 && ionice -c 3 true >/dev/null 2>&1; then
    low_prio+=(ionice -c 3)
fi

uv_sync_cmd=(${low_prio[@]+"${low_prio[@]}"} uv sync --directory "$worktree" --locked --extra host)
case "${UV_OFFLINE:-}" in
    1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn])
        run_step "${uv_sync_cmd[@]}" --offline
        ;;
    *)
        if ! run_step "${uv_sync_cmd[@]}" --offline; then
            echo "Offline uv sync missed cache; retrying online..." | tee -a "$log_file" >&2
            run_step "${uv_sync_cmd[@]}"
        fi
        ;;
esac

for opt in ffmpeg ffprobe jq rg; do
    if ! command -v "$opt" >/dev/null 2>&1; then
        echo "WARNING: $opt not found; media and installed system tests require it." >&2
    fi
done
if ! unshare -Urn bash -c 'ip link set lo up' >/dev/null 2>&1; then
    echo "WARNING: unprivileged unshare -Urn unavailable; offline network-isolated runs require it." >&2
fi
