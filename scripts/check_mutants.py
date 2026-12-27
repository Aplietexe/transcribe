"""Standing mutation challenge gate: every critical single-line mutant MUST be killed.

Runs against disposable copies of `src/` (never touches the checkout).
Cost: $0.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
JOBS_ENV = "TRANSCRIBE_MUTANT_JOBS"
_SUITE_PRIORITY: dict[str, int] = {
    "tests/integration/test_races.py": 0,
    "tests/integration/test_coordinator.py": 1,
    "tests/integration/test_transport.py": 2,
}


@dataclass(frozen=True)
class Mutant:
    name: str
    relpath: str
    old: str
    new: str
    tests: tuple[str, ...]


@dataclass(frozen=True)
class MutantOutcome:
    mutant: Mutant
    status: Literal["killed", "survived", "error"]
    detail: str = ""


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


def _parse_positive_int(raw: str, source: str) -> int:
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(f"{source} must be a positive integer, got {raw!r}")
    parsed = int(raw)
    if parsed < 1:
        raise ValueError(f"{source} must be a positive integer, got {raw!r}")
    return parsed


def _positive_int_arg(raw: str) -> int:
    try:
        return _parse_positive_int(raw, "--jobs")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_jobs(cli_jobs: int | None) -> int:
    if cli_jobs is not None:
        return cli_jobs
    env_raw = os.environ.get(JOBS_ENV)
    if env_raw is not None:
        return _parse_positive_int(env_raw, JOBS_ENV)
    return min(4, os.cpu_count() or 1)


def _temp_parent() -> str | None:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        return str(shm)
    return None


def _schedule_key(index: int) -> tuple[int, int]:
    mutant = MUTANTS[index]
    rank = min(
        (
            _SUITE_PRIORITY.get(test, 3 if test.startswith("tests/integration/") else 4)
            for test in mutant.tests
        ),
        default=4,
    )
    return (rank, index)


def _run_mutant(mutant: Mutant, temp_parent: str | None) -> MutantOutcome:
    try:
        with tempfile.TemporaryDirectory(
            prefix="transcribe-mutant-", dir=temp_parent
        ) as td:
            td_path = Path(td)
            src_copy = td_path / "src"
            shutil.copytree(
                ROOT / "src",
                src_copy,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            target = src_copy / mutant.relpath
            original = target.read_text(encoding="utf-8")
            if mutant.old not in original:
                return MutantOutcome(
                    mutant,
                    "error",
                    f"pattern not found in {mutant.relpath}",
                )
            mutated = original.replace(mutant.old, mutant.new, 1)
            if mutated == original:
                return MutantOutcome(
                    mutant,
                    "error",
                    f"mutation was a no-op in {mutant.relpath}",
                )
            target.write_text(mutated, encoding="utf-8")

            env = dict(os.environ)
            env["PYTHONPATH"] = f"{src_copy}{os.pathsep}{ROOT}"
            cache_dir = td_path / "pc"
            basetemp = td_path / "bt"
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-x",
                    "-p",
                    "no:cov",
                    "-o",
                    f"cache_dir={cache_dir}",
                    "--basetemp",
                    str(basetemp),
                    *mutant.tests,
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return MutantOutcome(mutant, "error", "timed out after 120s")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        return MutantOutcome(mutant, "error", f"{type(exc).__name__}: {exc}")

    if run.returncode == 0:
        return MutantOutcome(mutant, "survived", mutant.relpath)
    if run.returncode == 1:
        return MutantOutcome(mutant, "killed")
    summary = (run.stderr or run.stdout).strip().splitlines()
    tail = summary[-1] if summary else "no output"
    return MutantOutcome(
        mutant,
        "error",
        f"pytest exited {run.returncode}: {tail}",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the standing 14-mutant verification gate."
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=_positive_int_arg,
        default=None,
        help=(
            f"Number of parallel workers (overrides {JOBS_ENV}; "
            "default: min(4, os.cpu_count() or 1))"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        jobs = _resolve_jobs(args.jobs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    ordered_indices = sorted(range(len(MUTANTS)), key=_schedule_key)
    temp_parent = _temp_parent()
    workers = min(jobs, len(MUTANTS))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            i: pool.submit(_run_mutant, MUTANTS[i], temp_parent)
            for i in ordered_indices
        }
        outcomes = [futures[i].result() for i in range(len(MUTANTS))]

    survivors: list[str] = []
    errors: list[str] = []
    for outcome in outcomes:
        if outcome.status == "killed":
            print(f"KILLED:   {outcome.mutant.name}")
        elif outcome.status == "survived":
            print(f"SURVIVED: {outcome.mutant.name} ({outcome.mutant.relpath})")
            survivors.append(outcome.mutant.name)
        else:
            print(f"ERROR:    {outcome.mutant.name} ({outcome.detail})")
            errors.append(outcome.mutant.name)

    if survivors or errors:
        if survivors:
            print(f"\n{len(survivors)} mutant(s) survived: {', '.join(survivors)}")
        if errors:
            print(f"\n{len(errors)} mutant(s) errored: {', '.join(errors)}")
        return 1
    print(f"\nAll {len(MUTANTS)} critical mutants killed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
