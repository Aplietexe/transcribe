#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
source_file="$repo_root/scripts/t3-workflows/transcribe-factory.ts"
target_dir="${T3CODE_WORKFLOWS:-$HOME/.t3/workflows}"
target_file="$target_dir/transcribe-factory.ts"

mkdir -p "$target_dir"
# Install a copy rather than a symlink so switching branches in the checkout
# cannot alter or remove a workflow version while runs are parked on asks.
rm -f "$target_file"
install -m 0644 "$source_file" "$target_file"

echo "Installed $target_file from $source_file"
echo "Re-run this script from main after updating transcribe-factory.ts (bump \`version\` if runs are active)."
echo "Enable Settings -> Labs -> Workflows in T3 Code to activate it."
