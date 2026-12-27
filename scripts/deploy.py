"""Deploy the locked workers to one or more enrolled Modal workspaces."""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from transcribe.billing import verified
from transcribe.config import Workspace, settings
from transcribe.model import APP, Failure


def _scrubbed_env(
    *, profile: str | None = None, unbuffered: bool = False
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}
    if profile is not None:
        env["MODAL_PROFILE"] = profile
    if unbuffered:
        env["PYTHONUNBUFFERED"] = "1"
    return env


def _deploy_cmd(profile: str, app_name: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "modal",
        "deploy",
        "--profile",
        profile,
        "--env",
        "main",
        "--name",
        app_name,
        "workers/app.py",
    ]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profiles",
        nargs="*",
        metavar="profile",
        help="one or more enrolled Modal profile names to deploy or check",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="target all enrolled workspaces from config.toml in preference order",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check identity and billing without deploying",
    )
    parser.add_argument(
        "--app",
        default=APP,
        help=f"Modal application name to deploy (default: {APP})",
    )
    args = parser.parse_args(argv)
    if args.all and args.profiles:
        parser.error("cannot combine --all with explicit profile names")
    if not args.all and not args.profiles:
        parser.error("provide at least one profile name or --all")
    seen: set[str] = set()
    for profile in args.profiles:
        if profile in seen:
            parser.error(f"duplicate profile: {profile}")
        seen.add(profile)
    return args


def _resolve_routes(profiles: list[str], *, deploy_all: bool) -> list[Workspace]:
    configured = settings().workspace
    if deploy_all:
        if not configured:
            raise Failure("no enrolled workspaces configured", 77)
        routes = list(configured)
    else:
        by_profile = {w.profile: w for w in configured}
        routes = []
        for profile in profiles:
            route = by_profile.get(profile)
            if route is None:
                raise Failure(
                    f"check the $0 spend limit before enrolling this profile ({profile})",
                    77,
                )
            routes.append(route)
    today = datetime.now(UTC).date()
    for route in routes:
        if not verified(route.verified_on, today):
            raise Failure(
                f"check the $0 spend limit before enrolling this profile ({route.profile})",
                77,
            )
    return routes


def _preflight_credits(routes: list[Workspace], *, app_name: str) -> None:
    from transcribe.provider import ModalAccount

    async def check_one(route: Workspace) -> Decimal:
        async with AsyncExitStack() as lifetime:
            account = await ModalAccount.connect(route, lifetime, app_name=app_name)
            return await account.remaining()

    async def check_all() -> list[Decimal | BaseException]:
        return list(
            await asyncio.gather(
                *(check_one(route) for route in routes),
                return_exceptions=True,
            )
        )

    results = asyncio.run(check_all())
    policy_failure: Failure | None = None
    other_failure: Failure | None = None
    unexpected_error: BaseException | None = None
    low_headroom: list[str] = []

    for route, result in zip(routes, results, strict=True):
        if isinstance(result, Failure):
            if result.code == 77:
                if policy_failure is None:
                    policy_failure = result
            elif other_failure is None:
                other_failure = result
        elif isinstance(result, BaseException):
            if unexpected_error is None:
                unexpected_error = result
        else:
            print(
                f"{route.name} has ${result:.2f} in estimated Starter credit",
                flush=True,
            )
            if result < 2:
                low_headroom.append(route.name)

    if policy_failure is not None:
        raise policy_failure
    if other_failure is not None:
        raise other_failure
    if unexpected_error is not None:
        raise unexpected_error
    if low_headroom:
        if len(routes) == 1:
            raise Failure("insufficient deployment headroom", 75)
        raise Failure(
            f"insufficient deployment headroom ({', '.join(low_headroom)})", 75
        )


def _check_worker_locks(root: Path) -> None:
    lock_env = _scrubbed_env()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                subprocess.run,
                ["uv", "lock", "--check", "--project", root / "workers" / folder],
                env=lock_env,
                check=True,
            )
            for folder in ("ocr", "speech")
        ]
        wait(futures)
        for fut in futures:
            fut.result()


def _deploy_parallel(routes: list[Workspace], *, app_name: str, root: Path) -> None:
    output_lock = threading.Lock()
    procs_lock = threading.Lock()
    active_procs: list[subprocess.Popen[str]] = []

    def run_one(route: Workspace) -> int:
        env = _scrubbed_env(profile=route.profile, unbuffered=True)
        with subprocess.Popen(
            _deploy_cmd(route.profile, app_name),
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as proc:
            with procs_lock:
                active_procs.append(proc)
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    text = line if line.endswith("\n") else f"{line}\n"
                    with output_lock:
                        sys.stdout.write(f"[{route.profile}] {text}")
                        sys.stdout.flush()
                return proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                with procs_lock:
                    if proc in active_procs:
                        active_procs.remove(proc)

    with ThreadPoolExecutor(max_workers=len(routes)) as executor:
        futures = [(route, executor.submit(run_one, route)) for route in routes]
        failures: list[str] = []
        try:
            for route, fut in futures:
                rc = fut.result()
                if rc != 0:
                    failures.append(f"{route.profile} (exit {rc})")
        except BaseException:
            with procs_lock:
                for proc in active_procs:
                    if proc.poll() is None:
                        proc.terminate()
            raise
    if failures:
        raise Failure(f"modal deploy failed for: {', '.join(failures)}", 1)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    for variable in tuple(os.environ):
        if variable.startswith("MODAL_"):
            del os.environ[variable]

    routes = _resolve_routes(args.profiles, deploy_all=args.all)
    _preflight_credits(routes, app_name=args.app)
    if args.check:
        return

    root = Path(__file__).resolve().parents[1]
    _check_worker_locks(root)

    if len(routes) == 1:
        route = routes[0]
        subprocess.run(
            _deploy_cmd(route.profile, args.app),
            cwd=root,
            env=_scrubbed_env(profile=route.profile),
            check=True,
        )
        return

    _deploy_parallel(routes, app_name=args.app, root=root)


if __name__ == "__main__":
    try:
        main()
    except Failure as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(exc.code)
