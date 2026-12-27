"""Standing mutation challenge gate: every critical single-line mutant MUST be killed.

Runs against disposable copies of `src/` (never touches the checkout).
Cost: $0.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Mutant:
    name: str
    relpath: str
    old: str
    new: str
    tests: tuple[str, ...]


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        "billing-ignore-plan-cost",
        "transcribe/billing.py",
        'or adjustments.get("Plan Cost") != 0',
        "or False",
        ("tests/unit/test_billing.py",),
    ),
    Mutant(
        "billing-required-tenfold-low",
        "transcribe/billing.py",
        'return Decimal("0.50") + Decimal(seconds) * Decimal("0.00050")',
        'return Decimal("0.05") + Decimal(seconds) * Decimal("0.00005")',
        ("tests/unit/test_billing.py",),
    ),
    Mutant(
        "billing-verified-allows-future",
        "transcribe/billing.py",
        "return 0 <= (today - checked).days < 31",
        "return (today - checked).days < 31",
        ("tests/unit/test_billing.py",),
    ),
    Mutant(
        "billing-60s-recheck-disabled",
        "transcribe/billing.py",
        "if not self.left or now - self.checked >= 60:",
        "if not self.left or now - self.checked >= 6000:",
        ("tests/unit/test_billing.py",),
    ),
    Mutant(
        "billing-recovery-ignores-recorded-workspace",
        "transcribe/billing.py",
        "if w.name == recover:",
        "if True:",
        ("tests/unit/test_billing.py",),
    ),
    Mutant(
        "host-window-100-instead-of-4",
        "transcribe/host.py",
        "for _ in range(4):",
        "for _ in range(100):",
        ("tests/integration/test_coordinator.py",),
    ),
    Mutant(
        "host-refill-after-sibling-failure",
        "transcribe/host.py",
        "if not any(\n                t.done() and not t.cancelled() and t.exception() for t in tasks.values()\n            ):\n                start()",
        "start()",
        ("tests/integration/test_coordinator.py",),
    ),
    Mutant(
        "cache-skip-post-lock-recheck",
        "transcribe/cache.py",
        "            entry = read(path, key)\n            if isinstance(entry, Complete):\n                return validate(request, entry.result)",
        "            entry = None",
        ("tests/integration/test_races.py",),
    ),
    Mutant(
        "cache-drop-failed-generation-check",
        "transcribe/cache.py",
        "            if isinstance(entry, Failed):\n                if entry != hit:\n                    raise Failure(entry.message, entry.code)\n                entry = None",
        "            if isinstance(entry, Failed):\n                entry = None",
        ("tests/integration/test_coordinator.py",),
    ),
    Mutant(
        "cache-skip-key-mismatch-check",
        "transcribe/cache.py",
        '    if entry.key != key:\n        raise Failure(f"cache key mismatch at {key}")',
        "    pass",
        ("tests/integration/test_transport.py",),
    ),
    Mutant(
        "model-omit-lang-and-settings-from-key",
        "transcribe/model.py",
        "            self.lang,\n            self.revision,\n            self.settings,",
        "            self.scope,",
        ("tests/unit/test_model.py",),
    ),
    Mutant(
        "config-skip-nfd-normalization",
        "transcribe/config.py",
        '    text = unicodedata.normalize("NFC", str(path))',
        "    text = str(path)",
        ("tests/unit/test_config.py",),
    ),
    Mutant(
        "render-drop-latex-word-boundary",
        "transcribe/render.py",
        're.escape(c) + ("(?![A-Za-z])" if c[-1].isalpha() else "") for c in SYMBOLS',
        "re.escape(c) for c in SYMBOLS",
        ("tests/unit/test_render.py",),
    ),
    Mutant(
        "cli-skip-result-kind-validation",
        "transcribe/cli.py",
        "            validate_result(request, event.result)",
        "            pass",
        ("tests/unit/test_cli.py",),
    ),
)


def killed(mutant: Mutant) -> bool:
    with tempfile.TemporaryDirectory(prefix="transcribe-mutant-") as td:
        root = Path(td)
        src = root / "src"
        shutil.copytree(ROOT / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
        target = src / mutant.relpath
        original = target.read_text(encoding="utf-8")
        mutated = original.replace(mutant.old, mutant.new, 1)
        if mutated == original:
            raise ValueError(f"mutation did not change {mutant.relpath}")
        target.write_text(mutated, encoding="utf-8")

        report = root / "junit.xml"
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cov",
                "-p",
                "no:cacheprovider",
                f"--basetemp={root / 'tmp'}",
                f"--junitxml={report}",
                *mutant.tests,
            ],
            cwd=ROOT,
            env=dict(
                os.environ,
                PYTHONPATH=os.pathsep.join((str(src), str(ROOT))),
                HYPOTHESIS_STORAGE_DIRECTORY=str(root / ".hypothesis"),
            ),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if run.returncode == 0:
            return False
        if run.returncode == 1 and report.is_file():
            # With -x, pytest also exits 1 on collection and fixture errors.
            suite = ET.parse(report)
            if (
                suite.find(".//testcase/failure") is not None
                and suite.find(".//error") is None
                and suite.find(".//skipped") is None
            ):
                return True
        raise RuntimeError(
            f"pytest exited {run.returncode} without a clean test failure\n"
            f"{run.stdout}{run.stderr}"
        )


def main() -> int:
    failed = False
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        jobs = [(m, pool.submit(killed, m)) for m in MUTANTS]
        for mutant, future in jobs:
            try:
                if future.result():
                    print(f"KILLED:   {mutant.name}")
                else:
                    print(f"SURVIVED: {mutant.name} ({mutant.relpath})")
                    failed = True
            except (
                OSError,
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
                ET.ParseError,
            ) as exc:
                print(f"ERROR:    {mutant.name}: {exc}", file=sys.stderr)
                failed = True
    if failed:
        return 1
    print(f"\nAll {len(MUTANTS)} critical mutants killed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
