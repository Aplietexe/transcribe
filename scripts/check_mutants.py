"""Standing mutation challenge gate: every critical single-line mutant MUST be killed.

Runs against disposable copies of `src/` (never touches the checkout).
Cost: $0, ~25 seconds.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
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


def main() -> int:
    survivors: list[str] = []
    for mutant in MUTANTS:
        with tempfile.TemporaryDirectory(prefix="transcribe-mutant-") as td:
            src_copy = Path(td) / "src"
            shutil.copytree(ROOT / "src", src_copy)
            target = src_copy / mutant.relpath
            original = target.read_text(encoding="utf-8")
            assert mutant.old in original, (
                f"Mutant {mutant.name}: pattern not found in {mutant.relpath}"
            )
            mutated = original.replace(mutant.old, mutant.new, 1)
            assert mutated != original
            target.write_text(mutated, encoding="utf-8")

            env = dict(os.environ)
            env["PYTHONPATH"] = f"{src_copy}:{ROOT}"
            run = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", "--no-cov", *mutant.tests],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if run.returncode == 0:
                print(f"SURVIVED: {mutant.name} ({mutant.relpath})")
                survivors.append(mutant.name)
            else:
                print(f"KILLED:   {mutant.name}")
    if survivors:
        print(f"\n{len(survivors)} mutant(s) survived: {', '.join(survivors)}")
        return 1
    print(f"\nAll {len(MUTANTS)} critical mutants killed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
