from dataclasses import replace

import pytest

from scripts import check_mutants


@pytest.mark.parametrize(
    "source",
    [
        None,
        "",
        "raise ImportError('collection failed')",
        "def test_broken(missing_fixture): pass",
        "def test_fail(): assert False\ndef teardown_function(): raise RuntimeError",
        "import pytest\ndef test_skip(): pytest.skip()\ndef test_fail(): assert False",
    ],
    ids=[
        "missing",
        "empty",
        "collection",
        "fixture",
        "failure-and-error",
        "failure-and-skip",
    ],
)
def test_pytest_errors_do_not_kill_mutants(tmp_path, monkeypatch, capsys, source):
    test = tmp_path / "test_broken.py"
    if source is not None:
        test.write_text(source, encoding="utf-8")
    mutant = replace(check_mutants.MUTANTS[0], tests=(str(test),))
    monkeypatch.setattr(check_mutants, "MUTANTS", (mutant,))

    assert check_mutants.main() != 0
    output = capsys.readouterr()
    assert "KILLED" not in output.out
    assert mutant.name in output.err
    assert "pytest exited" in output.err
