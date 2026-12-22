#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
source_file="$repo_root/scripts/t3-workflows/transcribe-factory.ts"
target_dir="${T3CODE_WORKFLOWS:-$HOME/.t3/workflows}"
target_file="$target_dir/transcribe-factory.ts"

mkdir -p "$target_dir"
# Install an atomic copy rather than a symlink so switching branches in the checkout
# cannot alter or remove a workflow version while runs are parked on asks, and there
# is never a missing-file window during reinstall.
tmp_file=$(mktemp "$target_dir/.transcribe-factory.ts.tmp.XXXXXX")
trap 'rm -f "$tmp_file"' EXIT
install -m 0644 "$source_file" "$tmp_file"
mv -f "$tmp_file" "$target_file"
trap - EXIT

echo "Installed $target_file from $source_file"
echo "If workflow runs are active or parked on asks when changing control flow, keep the previous"
echo "workflow version defined alongside the new version until older runs end (or wait before reinstalling)."
echo "Register ~/code/transcribe as a T3 project and enable Settings -> Labs -> Workflows to activate it."
