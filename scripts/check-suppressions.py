#!/usr/bin/env python3
"""Fail if Python sources or linter/typechecker configs contain disallowed suppressions."""

from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", ".audit"}
STRAY_CONFIG_NAMES = {
    ".ignore",
    "ruff.toml",
    ".ruff.toml",
    "ty.toml",
    ".flake8",
    "mypy.ini",
    "pyrightconfig.json",
}
NESTED_GITIGNORE_DIRS = ("src", "tests", "scripts", "workers")
ALLOWED_RUFF_EXTEND_EXCLUDE = {"probes"}
REQUIRED_TY_INCLUDES = {"src", "tests", "workers", "scripts"}

PYTHON_SUPPRESSION = re.compile(
    r"#\s*(?:"
    r"(?:(?:ruff|flake8)\s*:\s*)?noqa"
    r"|ruff\s*:\s*(?:ignore|file-ignore|disable|enable|isort)"
    r"|isort\s*:\s*(?:skip|skip_file|off|on|split)"
    r"|fmt\s*:\s*(?:off|on|skip)"
    r"|yapf\s*:\s*(?:disable|enable)"
    r"|(?:type|ty|pyright)\s*:\s*ignore"
    r")\b",
    re.IGNORECASE,
)
WORKER_GPU_IMPORT_IGNORE = re.compile(r"^#\s*ty:\s*ignore\[import-not-found\]$")
ALLOWED_WORKER_GPU_FILE = Path("workers/app.py")


def _in_skip_dir(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)


def iter_files(base: Path, pattern: str = "*.py") -> list[Path]:
    if not base.exists():
        return []
    found: list[Path] = []
    for path in sorted(base.rglob(pattern)):
        if _in_skip_dir(path):
            continue
        if path.is_file():
            found.append(path)
    return found


def _check_no_type_check_ast(rel: Path, text: str) -> list[str]:
    hits: list[str] = []
    tree = ast.parse(text, filename=str(rel))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (
            "typing",
            "typing_extensions",
        ):
            for alias in node.names:
                if alias.name == "no_type_check":
                    hits.append(
                        f"{rel}:{node.lineno}: disallowed `no_type_check` import"
                    )
        elif isinstance(node, ast.Attribute) and node.attr == "no_type_check":
            hits.append(f"{rel}:{node.lineno}: disallowed `no_type_check` attribute")
        elif isinstance(node, ast.Name) and node.id == "no_type_check":
            hits.append(f"{rel}:{node.lineno}: disallowed `no_type_check` reference")
    return hits


def check_python(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    hits: list[str] = []
    rel = path.relative_to(ROOT)
    allow_worker_gpu_import = rel == ALLOWED_WORKER_GPU_FILE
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
    hits.extend(_check_no_type_check_ast(rel, text))
    return hits


def _check_ruff_table(rel: Path, table: dict[str, Any], prefix: str) -> list[str]:
    hits: list[str] = []
    for key in (
        "ignore",
        "extend-ignore",
        "per-file-ignores",
        "extend-per-file-ignores",
        "select",
        "extend",
        "include",
    ):
        if table.get(key):
            hits.append(f"{rel}: [{prefix}] disallows `{key}`")
    if table.get("exclude"):
        hits.append(f"{rel}: [{prefix}] disallows `exclude`")
    ext_exclude = table.get("extend-exclude")
    if ext_exclude is not None and (
        not isinstance(ext_exclude, list)
        or not set(ext_exclude).issubset(ALLOWED_RUFF_EXTEND_EXCLUDE)
    ):
        hits.append(
            f"{rel}: [{prefix}] `extend-exclude` may only contain {sorted(ALLOWED_RUFF_EXTEND_EXCLUDE)}"
        )
    return hits


def check_pyproject(path: Path) -> list[str]:
    rel = path.relative_to(ROOT)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return []
    hits: list[str] = []

    ruff = tool.get("ruff")
    if isinstance(ruff, dict):
        hits.extend(_check_ruff_table(rel, ruff, "tool.ruff"))
        lint = ruff.get("lint")
        if isinstance(lint, dict):
            hits.extend(_check_ruff_table(rel, lint, "tool.ruff.lint"))
        fmt = ruff.get("format")
        if isinstance(fmt, dict) and fmt.get("exclude"):
            hits.append(f"{rel}: [tool.ruff.format] disallows `exclude`")

    ty = tool.get("ty")
    if isinstance(ty, dict):
        rules = ty.get("rules")
        if isinstance(rules, dict):
            for rule, level in rules.items():
                if str(level).lower() == "ignore":
                    hits.append(f"{rel}: [tool.ty.rules] disallows ignoring `{rule}`")
        analysis = ty.get("analysis")
        if isinstance(analysis, dict) and analysis.get("allowed-unresolved-imports"):
            hits.append(
                f"{rel}: [tool.ty.analysis] disallows `allowed-unresolved-imports`"
            )
        overrides = ty.get("overrides")
        if isinstance(overrides, list):
            for idx, entry in enumerate(overrides):
                if not isinstance(entry, dict):
                    continue
                if isinstance(entry.get("rules"), dict):
                    for rule, level in entry["rules"].items():
                        if str(level).lower() == "ignore":
                            hits.append(
                                f"{rel}: [[tool.ty.overrides]][{idx}] disallows ignoring `{rule}`"
                            )
                ov_analysis = entry.get("analysis")
                if isinstance(ov_analysis, dict) and ov_analysis.get(
                    "allowed-unresolved-imports"
                ):
                    hits.append(
                        f"{rel}: [[tool.ty.overrides]][{idx}].analysis disallows `allowed-unresolved-imports`"
                    )
                if entry.get("exclude"):
                    hits.append(
                        f"{rel}: [[tool.ty.overrides]][{idx}] disallows `exclude`"
                    )
        src = ty.get("src")
        if isinstance(src, dict):
            if src.get("exclude"):
                hits.append(f"{rel}: [tool.ty.src] disallows `exclude`")
            if rel == Path("pyproject.toml"):
                include = src.get("include")
                if not isinstance(include, list) or not REQUIRED_TY_INCLUDES.issubset(
                    set(include)
                ):
                    hits.append(
                        f"{rel}: [tool.ty.src] `include` must cover {sorted(REQUIRED_TY_INCLUDES)}"
                    )

    if rel == Path("pyproject.toml") and (
        not isinstance(ty, dict) or not isinstance(ty.get("src"), dict)
    ):
        hits.append(f"{rel}: missing [tool.ty.src] coverage declaration")

    return hits


def check_stray_configs() -> list[str]:
    hits: list[str] = []
    for name in sorted(STRAY_CONFIG_NAMES):
        for path in iter_files(ROOT, name):
            hits.append(
                f"{path.relative_to(ROOT)}: standalone linter/typechecker/ignore config is disallowed"
            )
    for subdir in NESTED_GITIGNORE_DIRS:
        for path in iter_files(ROOT / subdir, ".gitignore"):
            hits.append(
                f"{path.relative_to(ROOT)}: nested .gitignore inside source/test tree is disallowed"
            )
    return hits


def check_ignored_tracked_files() -> list[str]:
    if not (ROOT / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-ci", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [
            f"git ls-files -ci --exclude-standard failed (rc={proc.returncode}): {proc.stderr.strip()}"
        ]
    return [
        f"{line}: tracked file is matched by .gitignore (hides it from ruff/ty)"
        for line in proc.stdout.splitlines()
        if line.strip()
    ]


def main() -> int:
    python_files = (
        iter_files(ROOT / "src")
        + iter_files(ROOT / "scripts")
        + iter_files(ROOT / "tests")
        + iter_files(ROOT / "workers")
    )
    pyproject_files = iter_files(ROOT, "pyproject.toml")

    violations: list[str] = []
    for path in python_files:
        violations.extend(check_python(path))
    for path in pyproject_files:
        violations.extend(check_pyproject(path))
    violations.extend(check_stray_configs())
    violations.extend(check_ignored_tracked_files())

    if violations:
        print("Disallowed lint or type suppressions found:", file=sys.stderr)
        for item in violations:
            print(f"  {item}", file=sys.stderr)
        return 1
    print(
        f"suppressions check passed ({len(python_files)} Python files, {len(pyproject_files)} pyproject.toml files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
