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

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    ".audit",
}
STRAY_CONFIG_NAMES = {
    ".ignore",
    "ruff.toml",
    ".ruff.toml",
    "ty.toml",
    ".flake8",
    "mypy.ini",
    "pyrightconfig.json",
}
SOURCE_DIRS = ("src", "scripts", "tests", "workers")
ALLOWED_RUFF_EXTEND_EXCLUDE = {"probes"}
DISALLOWED_OTHER_TOOL_TABLES = ("mypy", "pyright", "flake8", "isort")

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


def walk_files(base: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in base.walk():
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            path = dirpath / name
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
    hits: list[str] = []
    rel = path.relative_to(ROOT)
    allow_worker_gpu_import = rel == ALLOWED_WORKER_GPU_FILE
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string.strip()
        if not PYTHON_SUPPRESSION.search(comment):
            continue
        if (
            allow_worker_gpu_import
            and WORKER_GPU_IMPORT_IGNORE.match(comment)
            and re.match(r"^\s*(?:import|from)\s+", tok.line)
        ):
            continue
        hits.append(f"{rel}:{tok.start[0]}: {comment}")
    hits.extend(_check_no_type_check_ast(rel, text))
    return hits


def check_pyproject(path: Path) -> list[str]:
    rel = path.relative_to(ROOT)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    tool = data.get("tool")
    if tool is None:
        return (
            [f"{rel}: missing [tool.ty.src] coverage declaration"]
            if rel == Path("pyproject.toml")
            else []
        )
    if not isinstance(tool, dict):
        return [f"{rel}: [tool] must be a table"]
    hits: list[str] = []

    for forbidden_tool in DISALLOWED_OTHER_TOOL_TABLES:
        if forbidden_tool in tool:
            hits.append(f"{rel}: [tool.{forbidden_tool}] is disallowed")

    if rel != Path("pyproject.toml"):
        for forbidden_tool in ("ruff", "ty"):
            if forbidden_tool in tool:
                hits.append(
                    f"{rel}: [tool.{forbidden_tool}] is only permitted in root pyproject.toml"
                )
        return hits

    def check_keys(section: str, table: dict[str, object], allowed: str) -> None:
        hits.extend(
            f"{rel}: [{section}] key `{key}` is disallowed (allowlist: {allowed})"
            for key in sorted(set(table) - {allowed})
        )

    # Strict allowlist for root [tool.ruff]: only `extend-exclude = ["probes"]` is permitted.
    if "ruff" in tool:
        ruff = tool["ruff"]
        if not isinstance(ruff, dict):
            hits.append(f"{rel}: [tool.ruff] must be a table")
        else:
            check_keys("tool.ruff", ruff, "extend-exclude")
            if "extend-exclude" in ruff:
                ext_exclude = ruff["extend-exclude"]
                if not isinstance(ext_exclude, list) or not set(ext_exclude).issubset(
                    ALLOWED_RUFF_EXTEND_EXCLUDE
                ):
                    hits.append(
                        f"{rel}: [tool.ruff] `extend-exclude` may only contain {sorted(ALLOWED_RUFF_EXTEND_EXCLUDE)}"
                    )

    # Strict allowlist for root [tool.ty]: only `[tool.ty.src] include = [...]` covering all dirs.
    ty = tool.get("ty")
    if not isinstance(ty, dict):
        hits.append(f"{rel}: missing [tool.ty.src] coverage declaration")
        return hits

    check_keys("tool.ty", ty, "src")

    src = ty.get("src")
    if not isinstance(src, dict):
        hits.append(f"{rel}: missing [tool.ty.src] coverage declaration")
        return hits

    check_keys("tool.ty.src", src, "include")
    include = src.get("include")
    if not isinstance(include, list) or not set(SOURCE_DIRS).issubset(include):
        hits.append(f"{rel}: [tool.ty.src] `include` must cover {sorted(SOURCE_DIRS)}")

    return hits


def check_stray_configs(files: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT)
        if path.name in STRAY_CONFIG_NAMES:
            hits.append(
                f"{rel}: standalone linter/typechecker/ignore config is disallowed"
            )
        elif path.name == ".gitignore" and rel.parts[0] in SOURCE_DIRS:
            hits.append(
                f"{rel}: nested .gitignore inside source/test tree is disallowed"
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
    repo_files = walk_files(ROOT)
    python_files = [
        p
        for p in repo_files
        if p.suffix == ".py" and p.relative_to(ROOT).parts[0] in SOURCE_DIRS
    ]
    pyproject_files = [p for p in repo_files if p.name == "pyproject.toml"]

    violations: list[str] = []
    for path in python_files:
        violations.extend(check_python(path))
    for path in pyproject_files:
        violations.extend(check_pyproject(path))
    violations.extend(check_stray_configs(repo_files))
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
