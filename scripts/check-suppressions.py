#!/usr/bin/env python3
"""Fail if Python sources or linter/typechecker configs contain disallowed suppressions."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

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
PYTHON_SOURCE_DIRS = ("src", "scripts", "tests", "workers")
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

_PYTHON_DIR_ORDER = {name: idx for idx, name in enumerate(PYTHON_SOURCE_DIRS)}
_GITIGNORE_DIR_ORDER = {name: idx for idx, name in enumerate(NESTED_GITIGNORE_DIRS)}


class RepoTargets(NamedTuple):
    python_files: tuple[Path, ...]
    pyproject_files: tuple[Path, ...]
    stray_configs: tuple[Path, ...]
    nested_gitignores: tuple[Path, ...]


def collect_targets(root: Path = ROOT) -> RepoTargets:
    """Single pruned os.walk pass collecting all files checked by the guard."""
    python_files: list[Path] = []
    pyproject_files: list[Path] = []
    stray_configs: list[Path] = []
    nested_gitignores: list[Path] = []

    for dirpath_str, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        dirpath = Path(dirpath_str)
        rel_dir = dirpath.relative_to(root)
        top_dir = rel_dir.parts[0] if rel_dir.parts else ""
        in_python_dir = top_dir in _PYTHON_DIR_ORDER
        in_gitignore_dir = top_dir in _GITIGNORE_DIR_ORDER

        for name in filenames:
            if name == "pyproject.toml":
                path = dirpath / name
                if path.is_file():
                    pyproject_files.append(path)
            elif name in STRAY_CONFIG_NAMES:
                path = dirpath / name
                if path.is_file():
                    stray_configs.append(path)
            elif name == ".gitignore" and in_gitignore_dir:
                path = dirpath / name
                if path.is_file():
                    nested_gitignores.append(path)
            elif in_python_dir and name.endswith(".py"):
                path = dirpath / name
                if path.is_file():
                    python_files.append(path)

    python_files.sort(
        key=lambda p: (
            _PYTHON_DIR_ORDER[p.relative_to(root).parts[0]],
            p.relative_to(root).as_posix(),
        )
    )
    pyproject_files.sort(key=lambda p: p.relative_to(root).as_posix())
    stray_configs.sort(key=lambda p: (p.name, p.relative_to(root).as_posix()))
    nested_gitignores.sort(
        key=lambda p: (
            _GITIGNORE_DIR_ORDER[p.relative_to(root).parts[0]],
            p.relative_to(root).as_posix(),
        )
    )
    return RepoTargets(
        python_files=tuple(python_files),
        pyproject_files=tuple(pyproject_files),
        stray_configs=tuple(stray_configs),
        nested_gitignores=tuple(nested_gitignores),
    )


def _check_no_type_check_ast(rel: Path, text: str) -> list[str]:
    import ast

    rel_str = rel.as_posix()
    hits: list[str] = []
    tree = ast.parse(text, filename=rel_str)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (
            "typing",
            "typing_extensions",
        ):
            for alias in node.names:
                if alias.name == "no_type_check":
                    hits.append(
                        f"{rel_str}:{node.lineno}: disallowed `no_type_check` import"
                    )
        elif isinstance(node, ast.Attribute) and node.attr == "no_type_check":
            hits.append(
                f"{rel_str}:{node.lineno}: disallowed `no_type_check` attribute"
            )
        elif isinstance(node, ast.Name) and node.id == "no_type_check":
            hits.append(
                f"{rel_str}:{node.lineno}: disallowed `no_type_check` reference"
            )
    return hits


def _may_contain_no_type_check(text: str) -> bool:
    if "no_type_check" in text:
        return True
    if text.isascii():
        return False
    import unicodedata

    # Python normalizes non-ASCII identifiers via NFKC (PEP 3131).
    return "no_type_check" in unicodedata.normalize("NFKC", text)


def check_python(path: Path, root: Path = ROOT) -> list[str]:
    text = path.read_text(encoding="utf-8")
    hits: list[str] = []
    rel = path.relative_to(root)

    # Pre-filter: a suppression comment token is a substring of `text` ending at
    # newline/EOF, so PYTHON_SUPPRESSION.search(text) is a strict superset.
    if PYTHON_SUPPRESSION.search(text):
        import tokenize

        rel_str = rel.as_posix()
        lines = text.splitlines()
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
            hits.append(f"{rel_str}:{tok.start[0]}: {comment}")

    # Pre-filter: only run ast.parse when `no_type_check` can appear after NFKC.
    if _may_contain_no_type_check(text):
        hits.extend(_check_no_type_check_ast(rel, text))

    return hits


def check_pyproject(path: Path, root: Path = ROOT) -> list[str]:
    rel = path.relative_to(root)
    rel_str = rel.as_posix()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    tool = data.get("tool")
    if tool is None:
        return (
            [f"{rel_str}: missing [tool.ty.src] coverage declaration"]
            if rel == Path("pyproject.toml")
            else []
        )
    if not isinstance(tool, dict):
        return [f"{rel_str}: [tool] must be a table"]
    hits: list[str] = []

    for forbidden_tool in DISALLOWED_OTHER_TOOL_TABLES:
        if forbidden_tool in tool:
            hits.append(f"{rel_str}: [tool.{forbidden_tool}] is disallowed")

    if rel != Path("pyproject.toml"):
        for forbidden_tool in ("ruff", "ty"):
            if forbidden_tool in tool:
                hits.append(
                    f"{rel_str}: [tool.{forbidden_tool}] is only permitted in root pyproject.toml"
                )
        return hits

    # Strict allowlist for root [tool.ruff]: only `extend-exclude = ["probes"]` is permitted.
    if "ruff" in tool:
        ruff = tool["ruff"]
        if not isinstance(ruff, dict):
            hits.append(f"{rel_str}: [tool.ruff] must be a table")
        else:
            extra_ruff = sorted(set(ruff) - {"extend-exclude"})
            for key in extra_ruff:
                hits.append(
                    f"{rel_str}: [tool.ruff] key `{key}` is disallowed (allowlist: extend-exclude)"
                )
            if "extend-exclude" in ruff:
                ext_exclude = ruff["extend-exclude"]
                if not isinstance(ext_exclude, list) or not set(ext_exclude).issubset(
                    ALLOWED_RUFF_EXTEND_EXCLUDE
                ):
                    hits.append(
                        f"{rel_str}: [tool.ruff] `extend-exclude` may only contain {sorted(ALLOWED_RUFF_EXTEND_EXCLUDE)}"
                    )

    # Strict allowlist for root [tool.ty]: only `[tool.ty.src] include = [...]` covering all dirs.
    ty = tool.get("ty")
    if not isinstance(ty, dict):
        hits.append(f"{rel_str}: missing [tool.ty.src] coverage declaration")
        return hits

    extra_ty = sorted(set(ty) - {"src"})
    for key in extra_ty:
        hits.append(f"{rel_str}: [tool.ty] key `{key}` is disallowed (allowlist: src)")

    src = ty.get("src")
    if not isinstance(src, dict):
        hits.append(f"{rel_str}: missing [tool.ty.src] coverage declaration")
        return hits

    extra_src = sorted(set(src) - {"include"})
    for key in extra_src:
        hits.append(
            f"{rel_str}: [tool.ty.src] key `{key}` is disallowed (allowlist: include)"
        )
    include = src.get("include")
    if not isinstance(include, list) or not REQUIRED_TY_INCLUDES.issubset(set(include)):
        hits.append(
            f"{rel_str}: [tool.ty.src] `include` must cover {sorted(REQUIRED_TY_INCLUDES)}"
        )

    return hits


def check_stray_configs(targets: RepoTargets, root: Path = ROOT) -> list[str]:
    hits: list[str] = []
    for path in targets.stray_configs:
        hits.append(
            f"{path.relative_to(root).as_posix()}: standalone linter/typechecker/ignore config is disallowed"
        )
    for path in targets.nested_gitignores:
        hits.append(
            f"{path.relative_to(root).as_posix()}: nested .gitignore inside source/test tree is disallowed"
        )
    return hits


def check_ignored_tracked_files(root: Path = ROOT) -> list[str]:
    if not (root / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-ci", "--exclude-standard"],
        capture_output=True,
        text=True,
        encoding="utf-8",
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


def check_repo(root: Path = ROOT) -> tuple[list[str], int, int]:
    targets = collect_targets(root)
    violations: list[str] = []
    for path in targets.python_files:
        violations.extend(check_python(path, root=root))
    for path in targets.pyproject_files:
        violations.extend(check_pyproject(path, root=root))
    violations.extend(check_stray_configs(targets, root=root))
    violations.extend(check_ignored_tracked_files(root=root))
    return violations, len(targets.python_files), len(targets.pyproject_files)


def main(root: Path = ROOT) -> int:
    violations, py_count, pyproject_count = check_repo(root=root)
    if violations:
        print("Disallowed lint or type suppressions found:", file=sys.stderr)
        for item in violations:
            print(f"  {item}", file=sys.stderr)
        return 1
    print(
        f"suppressions check passed ({py_count} Python files, {pyproject_count} pyproject.toml files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
