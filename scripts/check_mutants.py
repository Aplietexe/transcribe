"""Standing mutation challenge gate: every critical single-line mutant MUST be killed.

Runs against disposable copies of `src/` in parallel (never touches the checkout).
Each mutant runs targeted `fast_tests` first (requiring strict `returncode == 1` to
count as KILLED) and automatically falls back to full `tests` if `fast_tests` exits 0.
Any exit code outside `(0, 1)` (syntax/collection/usage/no-tests error) fails hard so
broken imports or stale `fast_tests` node IDs never silently count as a kill.
Cost: $0, ~2-5 seconds.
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
SHM_ROOT = Path("/dev/shm")
MIN_SHM_FREE_BYTES = 128 * 1024 * 1024
DEFAULT_MAX_WORKERS = 6
PYTEST_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class Mutant:
    name: str
    relpath: str
    old: str
    new: str
    tests: tuple[str, ...]
    fast_tests: tuple[str, ...]


@dataclass(frozen=True)
class Outcome:
    mutant: Mutant
    status: Literal["KILLED", "SURVIVED", "ERROR"]
    via_fallback: bool = False
    detail: str = ""


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        "billing-ignore-plan-cost",
        "transcribe/billing.py",
        'or adjustments.get("Plan Cost") != 0',
        "or False",
        ("tests/unit/test_billing.py",),
        ("tests/unit/test_billing.py::test_billing_anomalies",),
    ),
    Mutant(
        "billing-required-tenfold-low",
        "transcribe/billing.py",
        'return Decimal("0.50") + Decimal(seconds) * Decimal("0.00050")',
        'return Decimal("0.05") + Decimal(seconds) * Decimal("0.00005")',
        ("tests/unit/test_billing.py",),
        ("tests/unit/test_billing.py::test_required_headroom",),
    ),
    Mutant(
        "billing-verified-allows-future",
        "transcribe/billing.py",
        "return 0 <= (today - checked).days < 31",
        "return (today - checked).days < 31",
        ("tests/unit/test_billing.py",),
        ("tests/unit/test_billing.py::test_verified_date_boundaries",),
    ),
    Mutant(
        "billing-60s-recheck-disabled",
        "transcribe/billing.py",
        "if not self.left or now - self.checked >= 60:",
        "if not self.left or now - self.checked >= 6000:",
        ("tests/unit/test_billing.py",),
        (
            "tests/unit/test_billing.py::test_router_failover_pinning_clock_and_recovery",
        ),
    ),
    Mutant(
        "billing-recovery-ignores-recorded-workspace",
        "transcribe/billing.py",
        "if w.name == recover:",
        "if True:",
        ("tests/unit/test_billing.py",),
        (
            "tests/unit/test_billing.py::test_router_mixed_error_precedence_and_recovery_on_second_workspace",
        ),
    ),
    Mutant(
        "host-window-100-instead-of-4",
        "transcribe/host.py",
        "for _ in range(4):",
        "for _ in range(100):",
        ("tests/integration/test_coordinator.py",),
        (
            "tests/integration/test_coordinator.py::test_sliding_window_cap_out_of_order_commit_and_stop_on_sibling_failure",
        ),
    ),
    Mutant(
        "host-refill-after-sibling-failure",
        "transcribe/host.py",
        "if not any(\n                t.done() and not t.cancelled() and t.exception() for t in tasks.values()\n            ):\n                start()",
        "start()",
        ("tests/integration/test_coordinator.py",),
        (
            "tests/integration/test_coordinator.py::test_sliding_window_cap_out_of_order_commit_and_stop_on_sibling_failure",
        ),
    ),
    Mutant(
        "cache-skip-post-lock-recheck",
        "transcribe/cache.py",
        "            entry = read(path, key)\n            if isinstance(entry, Complete):\n                return validate(request, entry.result)",
        "            entry = None",
        ("tests/integration/test_races.py",),
        ("tests/integration/test_races.py::test_overlap_both_legal_winners",),
    ),
    Mutant(
        "cache-drop-failed-generation-check",
        "transcribe/cache.py",
        "            if isinstance(entry, Failed):\n                if entry != hit:\n                    raise Failure(entry.message, entry.code)\n                entry = None",
        "            if isinstance(entry, Failed):\n                entry = None",
        ("tests/integration/test_coordinator.py",),
        (
            "tests/integration/test_coordinator.py::test_waiting_caller_shares_terminal_failure_and_fresh_invocation_can_retry",
        ),
    ),
    Mutant(
        "cache-skip-key-mismatch-check",
        "transcribe/cache.py",
        '    if entry.key != key:\n        raise Failure(f"cache key mismatch at {key}")',
        "    pass",
        ("tests/integration/test_transport.py",),
        (
            "tests/integration/test_transport.py::test_damaged_cache_cannot_trigger_replacement_upload[wrongkey]",
        ),
    ),
    Mutant(
        "model-omit-lang-and-settings-from-key",
        "transcribe/model.py",
        "            self.lang,\n            self.revision,\n            self.settings,",
        "            self.scope,",
        ("tests/unit/test_model.py",),
        ("tests/unit/test_model.py::test_frozen_golden_cache_keys",),
    ),
    Mutant(
        "config-skip-nfd-normalization",
        "transcribe/config.py",
        '    text = unicodedata.normalize("NFC", str(path))',
        "    text = str(path)",
        ("tests/unit/test_config.py",),
        ("tests/unit/test_config.py::test_drive_mount_rules_and_nfd_paths_on_linux",),
    ),
    Mutant(
        "render-drop-latex-word-boundary",
        "transcribe/render.py",
        're.escape(c) + ("(?![A-Za-z])" if c[-1].isalpha() else "") for c in SYMBOLS',
        "re.escape(c) for c in SYMBOLS",
        ("tests/unit/test_render.py",),
        (
            "tests/unit/test_render.py::test_book_markdown_has_every_selected_page_in_order",
        ),
    ),
    Mutant(
        "cli-skip-result-kind-validation",
        "transcribe/cli.py",
        "            validate_result(request, event.result)",
        "            pass",
        ("tests/unit/test_cli.py",),
        (
            "tests/unit/test_cli.py::test_unselected_or_mismatched_result_never_leaves_client",
        ),
    ),
)


def _temp_base() -> Path | None:
    env_tmp = os.environ.get("TMPDIR")
    if env_tmp:
        candidate = Path(env_tmp)
        try:
            if (
                candidate.is_dir()
                and os.access(candidate, os.W_OK | os.X_OK)
                and candidate.resolve().is_relative_to(SHM_ROOT.resolve())
                and shutil.disk_usage(candidate).free >= MIN_SHM_FREE_BYTES
            ):
                return candidate
        except OSError:
            pass
    try:
        if (
            SHM_ROOT.is_dir()
            and os.access(SHM_ROOT, os.W_OK | os.X_OK)
            and shutil.disk_usage(SHM_ROOT).free >= MIN_SHM_FREE_BYTES
        ):
            return SHM_ROOT
    except OSError:
        pass
    return None


def _parse_positive_int(raw: str, source: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{source} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{source} must be >= 1, got {value}")
    return value


def resolve_jobs(cli_jobs: int | None) -> int:
    if cli_jobs is not None:
        if cli_jobs < 1:
            raise ValueError(f"--jobs must be >= 1, got {cli_jobs}")
        return min(len(MUTANTS), cli_jobs)
    env_raw = os.environ.get("TRANSCRIBE_MUTANT_JOBS")
    if env_raw is not None and env_raw.strip() != "":
        return min(
            len(MUTANTS),
            _parse_positive_int(env_raw.strip(), "TRANSCRIBE_MUTANT_JOBS"),
        )
    return min(len(MUTANTS), max(1, min(DEFAULT_MAX_WORKERS, os.cpu_count() or 4)))


def _format_error_detail(phase: str, run: subprocess.CompletedProcess[str]) -> str:
    combined = "\n".join(
        part.strip() for part in (run.stdout, run.stderr) if part.strip()
    )
    tail = "\n".join(combined.splitlines()[-12:]) if combined else "<no output>"
    return f"{phase} exited with rc={run.returncode} (expected 0 or 1)\n{tail}"


def _run_pytest(
    cmd: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str] | str:
    try:
        return subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=PYTEST_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"pytest timed out after {PYTEST_TIMEOUT_SECONDS}s"


def check_mutant(mutant: Mutant, temp_base: Path | None) -> Outcome:
    with tempfile.TemporaryDirectory(
        prefix=f"transcribe-mutant-{mutant.name}-", dir=temp_base
    ) as td:
        root_td = Path(td)
        src_copy = root_td / "src"
        sub_tmp = root_td / "tmp"
        sub_tmp.mkdir()

        shutil.copytree(
            ROOT / "src",
            src_copy,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        target = src_copy / mutant.relpath
        original = target.read_text(encoding="utf-8")
        if mutant.old not in original:
            return Outcome(
                mutant,
                "ERROR",
                detail=f"pattern not found in {mutant.relpath}",
            )
        mutated = original.replace(mutant.old, mutant.new, 1)
        if mutated == original:
            return Outcome(
                mutant,
                "ERROR",
                detail=f"mutation produced no change in {mutant.relpath}",
            )
        target.write_text(mutated, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{src_copy}{os.pathsep}{ROOT}"
        env["TMPDIR"] = str(sub_tmp)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        if mutant.fast_tests:
            # Fast path: targeted killer node IDs with unneeded plugins disabled.
            # Strict rc == 1 is required to count as KILLED; any rc not in (0, 1)
            # (including rc == 5 for renamed/missing node IDs or rc == 2 for
            # syntax/import errors) fails hard so stale fast_tests or broken mutants
            # never silently pass.
            fast_cmd = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-x",
                "--no-header",
                "--tb=short",
                "-p",
                "no:cov",
                "-p",
                "no:anyio",
                "-p",
                "no:hypothesis",
                "-p",
                "no:cacheprovider",
                "--basetemp",
                str(root_td / "pytest-fast"),
                *mutant.fast_tests,
            ]
            fast_run = _run_pytest(fast_cmd, env)
            if isinstance(fast_run, str):
                return Outcome(mutant, "ERROR", detail=f"fast_tests: {fast_run}")
            if fast_run.returncode == 1:
                return Outcome(mutant, "KILLED")
            if fast_run.returncode != 0:
                return Outcome(
                    mutant,
                    "ERROR",
                    detail=_format_error_detail("fast_tests", fast_run),
                )

        # Fallback: if fast_tests returned 0 (e.g. an assertion moved within the module),
        # run the full test module with standard plugins enabled (only --no-cov) and
        # strict rc == 1 verification so refactors never silently miss a kill.
        used_fallback = bool(mutant.fast_tests)
        full_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "--no-cov",
            "-o",
            f"cache_dir={root_td / 'pytest-cache'}",
            "--basetemp",
            str(root_td / "pytest-full"),
            *mutant.tests,
        ]
        full_run = _run_pytest(full_cmd, env)
        if isinstance(full_run, str):
            return Outcome(
                mutant,
                "ERROR",
                via_fallback=used_fallback,
                detail=f"full tests: {full_run}",
            )
        if full_run.returncode == 1:
            return Outcome(mutant, "KILLED", via_fallback=used_fallback)
        if full_run.returncode == 0:
            return Outcome(mutant, "SURVIVED", via_fallback=used_fallback)
        return Outcome(
            mutant,
            "ERROR",
            via_fallback=used_fallback,
            detail=_format_error_detail("full tests", full_run),
        )


def _schedule_rank(mutant: Mutant) -> int:
    """Start slower integration mutants first to minimize parallel tail latency."""
    target = mutant.fast_tests[0] if mutant.fast_tests else mutant.tests[0]
    if "test_races.py" in target:
        return 0
    if target.startswith("tests/integration/"):
        return 1
    return 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 14-mutant standing challenge gate in parallel."
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help=(
            "Maximum concurrent mutant workers "
            f"(default: min({DEFAULT_MAX_WORKERS}, cpu_count), or TRANSCRIBE_MUTANT_JOBS)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        jobs = resolve_jobs(args.jobs)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    temp_base = _temp_base()
    survivors: list[str] = []
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {
            mutant: executor.submit(check_mutant, mutant, temp_base)
            for mutant in sorted(MUTANTS, key=_schedule_rank)
        }
        for mutant in MUTANTS:
            outcome = futures[mutant].result()
            if outcome.status == "KILLED":
                suffix = " (fallback)" if outcome.via_fallback else ""
                print(f"KILLED:   {outcome.mutant.name}{suffix}")
            elif outcome.status == "SURVIVED":
                print(f"SURVIVED: {outcome.mutant.name} ({outcome.mutant.relpath})")
                survivors.append(outcome.mutant.name)
            else:
                print(
                    f"ERROR:    {outcome.mutant.name} ({outcome.mutant.relpath}): "
                    f"{outcome.detail}"
                )
                errors.append(outcome.mutant.name)

    if survivors:
        print(f"\n{len(survivors)} mutant(s) survived: {', '.join(survivors)}")
    if errors:
        print(f"\n{len(errors)} mutant(s) errored: {', '.join(errors)}")
    if survivors or errors:
        return 1
    print(f"\nAll {len(MUTANTS)} critical mutants killed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
