"""Client-safe static source contract checks (runs without modal installed)."""

import ast
from pathlib import Path
from typing import get_args

from transcribe import model

ROOT = Path(__file__).resolve().parents[2]


def test_all_failure_codes_in_source_are_valid_wire_codes():
    allowed = {1, 2, 75, 77}
    assert set(get_args(get_args(model.ExitCode)[0])) == allowed
    assert model.Failure("probe").code in allowed

    checked = 0
    for path in sorted((ROOT / "src/transcribe").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if name not in {"Failure", "NotSubmitted", "TerminalFailure"}:
                continue
            checked += 1
            assert not any(isinstance(arg, ast.Starred) for arg in node.args), (
                f"{path.name}:{node.lineno} unpacks positional args into {name}"
            )
            assert all(kw.arg is not None for kw in node.keywords), (
                f"{path.name}:{node.lineno} unpacks keyword args into {name}"
            )
            code_node = node.args[1] if len(node.args) >= 2 else None
            for kw in node.keywords:
                if kw.arg == "code":
                    code_node = kw.value
            if code_node is None:
                continue
            if isinstance(code_node, ast.Attribute) and code_node.attr == "code":
                continue
            assert (
                isinstance(code_node, ast.Constant)
                and type(code_node.value) is int
                and code_node.value in allowed
            ), (
                f"{path.name}:{node.lineno} uses non-literal or undocumented code "
                f"{ast.unparse(code_node)!r}"
            )
    assert checked > 0
