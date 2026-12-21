"""Client-safe static source contract checks (runs without modal installed)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_all_failure_codes_in_source_are_valid_wire_codes():
    allowed = {1, 2, 75, 77}
    for path in sorted((ROOT / "src/transcribe").glob("*.py")):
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
            code_node = None
            if len(node.args) >= 2:
                code_node = node.args[1]
            for kw in node.keywords:
                if kw.arg == "code":
                    code_node = kw.value
            if isinstance(code_node, ast.Constant) and isinstance(code_node.value, int):
                assert code_node.value in allowed, (
                    f"{path.name}:{node.lineno} uses undocumented code {code_node.value}"
                )
