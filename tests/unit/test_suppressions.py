import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-suppressions.py"

VALID_ROOT_PYPROJECT = (
    "[project]\n"
    'name = "demo"\n\n'
    "[tool.ruff]\n"
    'extend-exclude = ["probes"]\n\n'
    "[tool.ty.src]\n"
    'include = ["src", "tests", "workers", "scripts"]\n'
)


def _load_guard() -> Any:
    spec = importlib.util.spec_from_file_location("check_suppressions_guard", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GUARD = _load_guard()


def _make_clean_repo(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text(VALID_ROOT_PYPROJECT, encoding="utf-8")
    for rel, body in (
        ("src/pkg.py", "def add(a: int, b: int) -> int:\n    return a + b\n"),
        ("tests/test_pkg.py", "def test_ok() -> None:\n    assert True\n"),
        ("scripts/tool.py", "VALUE = 1\n"),
        ("workers/app.py", "VALUE = 2\n"),
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    return tmp_path


def test_clean_repo_passes_and_prunes_skip_dirs(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    # Disallowed content inside SKIP_DIRS (including real .git/) must be pruned.
    for skip_dir in GUARD.SKIP_DIRS:
        folder = repo / skip_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ruff.toml").write_text("line-length = 80\n", encoding="utf-8")
        (folder / "bad.py").write_text("x = 1  " + "# " + "noqa\n", encoding="utf-8")
    (repo / "src" / "__pycache__").mkdir(parents=True)
    (repo / "src" / "__pycache__" / "cached.py").write_text(
        "x = 1  " + "# " + "noqa\n", encoding="utf-8"
    )
    # probes/ Python files are outside PYTHON_SOURCE_DIRS, so ignored.
    (repo / "probes").mkdir()
    (repo / "probes" / "scratch.py").write_text(
        "x = 1  " + "# " + "noqa\n", encoding="utf-8"
    )

    violations, py_count, pyproject_count = GUARD.check_repo(repo)
    assert violations == []
    assert py_count == 4
    assert pyproject_count == 1

    # Stray linter configs outside SKIP_DIRS (even in probes/) are still caught.
    (repo / "probes" / "ruff.toml").write_text("", encoding="utf-8")
    violations, _, _ = GUARD.check_repo(repo)
    assert violations == [
        "probes/ruff.toml: standalone linter/typechecker/ignore config is disallowed"
    ]


def test_python_comment_suppressions_caught(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    target = repo / "src" / "pkg.py"
    directives = (
        "noqa",
        "noqa: F401",
        "NOQA",
        "ruff: noqa",
        "flake8: noqa",
        "ruff: ignore",
        "ruff: file-ignore",
        "ruff: disable",
        "ruff: enable",
        "ruff: isort",
        "isort: skip",
        "isort: skip_file",
        "isort: off",
        "isort: on",
        "isort: split",
        "fmt: off",
        "fmt: on",
        "fmt: skip",
        "yapf: disable",
        "yapf: enable",
        "type: ignore",
        "type: ignore[arg-type]",
        "Type: Ignore",
        "ty: ignore",
        "ty: ignore[import-not-found]",
        "pyright: ignore",
    )
    for directive in directives:
        target.write_text(f"x = 1\ny = 2  # {directive}\n", encoding="utf-8")
        violations, _, _ = GUARD.check_repo(repo)
        assert len(violations) == 1, f"directive={directive!r} violations={violations}"
        assert violations[0].startswith("src/pkg.py:2: "), (
            f"directive={directive!r} violations={violations}"
        )


def test_comment_like_string_literals_are_not_false_positives(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    body = (
        'S1 = "' + "# " + 'noqa: F401"\n'
        'S2 = "' + "# " + 'type: ignore"\n'
        'S3 = "' + "# " + 'ty: ignore[import-not-found]"\n'
        'S4 = "no_type_' + 'check"\n'
    )
    (repo / "src" / "pkg.py").write_text(body, encoding="utf-8")
    violations, _, _ = GUARD.check_repo(repo)
    assert violations == []


def test_workers_app_gpu_import_allowlist(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    allowed_comment = "# " + "ty: ignore[import-not-found]"
    (repo / "workers" / "app.py").write_text(
        f"def load() -> None:\n"
        f"    import torch  {allowed_comment}\n"
        f"    from vllm import (  {allowed_comment}\n"
        f"        LLM,\n"
        f"    )\n",
        encoding="utf-8",
    )
    violations, _, _ = GUARD.check_repo(repo)
    assert violations == []

    # Non-import line in workers/app.py is rejected.
    (repo / "workers" / "app.py").write_text(
        f"x = 1  {allowed_comment}\n", encoding="utf-8"
    )
    violations, _, _ = GUARD.check_repo(repo)
    assert len(violations) == 1 and violations[0].startswith("workers/app.py:1:")

    # Different ty error code in workers/app.py is rejected.
    (repo / "workers" / "app.py").write_text(
        "import torch  " + "# " + "ty: ignore[unresolved-attribute]\n",
        encoding="utf-8",
    )
    violations, _, _ = GUARD.check_repo(repo)
    assert len(violations) == 1 and violations[0].startswith("workers/app.py:1:")

    # Same GPU import comment in a different worker file is rejected.
    (repo / "workers" / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "workers" / "other.py").write_text(
        f"import torch  {allowed_comment}\n", encoding="utf-8"
    )
    violations, _, _ = GUARD.check_repo(repo)
    assert len(violations) == 1 and violations[0].startswith("workers/other.py:1:")


def test_no_type_check_ast_bypasses_caught(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    target = repo / "src" / "pkg.py"
    cases = (
        "from typing import " + "no_type_" + "check\n",
        "from typing import " + "no_type_" + "check as ntc\n",
        "from typing_extensions import " + "no_type_" + "check\n",
        "import typing\n@typing." + "no_type_" + "check\ndef f(): pass\n",
        "fn = " + "no_type_" + "check\n",
        # Unicode NFKC homoglyph identifier (PEP 3131) normalizes to the banned name.
        "import typing\n@typing.\U0001d45b\U0001d45c_type_check\ndef f(): pass\n",
    )
    for source in cases:
        target.write_text(source, encoding="utf-8")
        violations, _, _ = GUARD.check_repo(repo)
        assert len(violations) == 1 and "disallowed" in violations[0], (
            f"source={source!r} violations={violations}"
        )


def test_root_pyproject_rules_enforced(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    pyproject = repo / "pyproject.toml"
    cases = (
        ('[project]\nname = "demo"\n', "missing [tool.ty.src]"),
        (VALID_ROOT_PYPROJECT + "\n[tool.mypy]\nstrict = false\n", "[tool.mypy]"),
        (VALID_ROOT_PYPROJECT + "\n[tool.pyright]\n", "[tool.pyright]"),
        (VALID_ROOT_PYPROJECT + "\n[tool.flake8]\n", "[tool.flake8]"),
        (VALID_ROOT_PYPROJECT + "\n[tool.isort]\n", "[tool.isort]"),
        (
            (
                '[tool.ruff]\nextend-exclude = ["probes", "src"]\n'
                '[tool.ty.src]\ninclude = ["src", "tests", "workers", "scripts"]\n'
            ),
            "extend-exclude",
        ),
        (
            (
                '[tool.ruff]\nextend-exclude = ["probes"]\nignore = ["E501"]\n'
                '[tool.ty.src]\ninclude = ["src", "tests", "workers", "scripts"]\n'
            ),
            "key `ignore` is disallowed",
        ),
        (
            (
                '[tool.ruff]\nextend-exclude = ["probes"]\n'
                '[tool.ty.src]\ninclude = ["src", "tests", "workers", "scripts"]\n'
                '[tool.ty.rules]\nfoo = "ignore"\n'
            ),
            "key `rules` is disallowed",
        ),
        (
            (
                '[tool.ruff]\nextend-exclude = ["probes"]\n'
                '[tool.ty.src]\ninclude = ["src", "tests"]\n'
            ),
            "must cover",
        ),
        (
            (
                '[tool.ruff]\nextend-exclude = ["probes"]\n'
                '[tool.ty.src]\ninclude = ["src", "tests", "workers", "scripts"]\n'
                'exclude = ["src"]\n'
            ),
            "key `exclude` is disallowed",
        ),
    )
    for toml_text, expected_fragment in cases:
        pyproject.write_text(toml_text, encoding="utf-8")
        violations, _, _ = GUARD.check_repo(repo)
        assert any(expected_fragment in v for v in violations), (
            f"expected={expected_fragment!r} violations={violations}"
        )


def test_nested_pyproject_rules_enforced(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    nested = repo / "workers" / "ocr" / "pyproject.toml"
    nested.parent.mkdir(parents=True, exist_ok=True)

    nested.write_text('[project]\nname = "ocr"\n', encoding="utf-8")
    violations, _, pyproject_count = GUARD.check_repo(repo)
    assert violations == []
    assert pyproject_count == 2

    nested.write_text("[tool.ruff]\n", encoding="utf-8")
    violations, _, _ = GUARD.check_repo(repo)
    assert any("only permitted in root pyproject.toml" in v for v in violations)

    nested.write_text("[tool.ty]\n", encoding="utf-8")
    violations, _, _ = GUARD.check_repo(repo)
    assert any("only permitted in root pyproject.toml" in v for v in violations)


def test_stray_config_files_caught(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    for config_name in sorted(GUARD.STRAY_CONFIG_NAMES):
        root_cfg = repo / config_name
        nested_cfg = repo / "src" / config_name
        root_cfg.write_text("", encoding="utf-8")
        nested_cfg.write_text("", encoding="utf-8")
        try:
            violations, _, _ = GUARD.check_repo(repo)
            assert violations == sorted(
                [
                    f"{config_name}: standalone linter/typechecker/ignore config is disallowed",
                    f"src/{config_name}: standalone linter/typechecker/ignore config is disallowed",
                ]
            ), f"config_name={config_name!r} violations={violations}"
        finally:
            root_cfg.unlink()
            nested_cfg.unlink()


def test_nested_gitignore_caught_while_root_gitignore_allowed(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    (repo / ".gitignore").write_text("*.log\n", encoding="utf-8")
    assert GUARD.check_repo(repo)[0] == []

    for subdir in ("src", "tests", "scripts", "workers"):
        nested = repo / subdir / ".gitignore"
        nested.write_text("*.py\n", encoding="utf-8")
        try:
            violations, _, _ = GUARD.check_repo(repo)
            assert violations == [
                f"{subdir}/.gitignore: nested .gitignore inside source/test tree is disallowed"
            ], f"subdir={subdir!r} violations={violations}"
        finally:
            nested.unlink()


def test_gitignore_hiding_tracked_file_caught(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "src/pkg.py"], check=True)

    (repo / ".gitignore").write_text("*.log\n", encoding="utf-8")
    assert GUARD.check_repo(repo)[0] == []

    (repo / ".gitignore").write_text("src/pkg.py\n", encoding="utf-8")
    violations, _, _ = GUARD.check_repo(repo)
    assert violations == [
        "src/pkg.py: tracked file is matched by .gitignore (hides it from ruff/ty)"
    ]


def test_cli_entrypoint_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_clean_repo(tmp_path)
    assert GUARD.main(repo) == 0
    captured = capsys.readouterr()
    assert "suppressions check passed (4 Python files, 1 pyproject.toml files)" in (
        captured.out
    )
    assert captured.err == ""

    (repo / "src" / "pkg.py").write_text("x = 1  " + "# " + "noqa\n", encoding="utf-8")
    assert GUARD.main(repo) == 1
    captured = capsys.readouterr()
    assert "Disallowed lint or type suppressions found:" in captured.err
    assert "src/pkg.py:1:" in captured.err

    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "suppressions check passed" in proc.stdout
