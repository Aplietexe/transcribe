#!/usr/bin/env python3
"""Fail if Python source files contain disallowed lint or type suppressions."""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", ".audit"}

PYTHON_SUPPRESSION = re.compile(
    r"#\s*(?:(?:(?:ruff|flake8)\s*:\s*)?noqa|ruff\s*:\s*(?:disable|enable|isort)|(?:type|ty|pyright)\s*:\s*ignore)\b",
    re.IGNORECASE,
)
WORKER_GPU_IMPORT_IGNORE = re.compile(r"^#\s*ty:\s*ignore\[import-not-found\]$")


def iter_files(base: Path) -> list[Path]:
    if not base.exists():
        return []
    found: list[Path] = []
    for path in sorted(base.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.is_file():
            found.append(path)
    return found


def check_python(path: Path, *, allow_worker_gpu_import: bool = False) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    hits: list[str] = []
    rel = path.relative_to(ROOT)
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string.strip()
        if not PYTHON_SUPPRESSION.search(comment):
            continue
        if allow_worker_gpu_import and WORKER_GPU_IMPORT_IGNORE.match(comment):
            line = lines[tok.start[0] - 1]
            if re.match(r"^\s*(?:import|from)\s+", line):
                continue
        hits.append(f"{rel}:{tok.start[0]}: {comment}")
    return hits


def main() -> int:
    strict_files = (
        iter_files(ROOT / "src")
        + iter_files(ROOT / "scripts")
        + iter_files(ROOT / "tests")
    )
    worker_files = iter_files(ROOT / "workers")
    violations: list[str] = []
    for path in strict_files:
        violations.extend(check_python(path))
    for path in worker_files:
        violations.extend(check_python(path, allow_worker_gpu_import=True))
    if violations:
        print("Disallowed lint or type suppressions found:", file=sys.stderr)
        for item in violations:
            print(f"  {item}", file=sys.stderr)
        return 1
    print(
        f"suppressions check passed ({len(strict_files)} strict, {len(worker_files)} worker Python files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
