"""Deploy the locked workers to one enrolled Modal workspace."""

import argparse
import asyncio
import os
import subprocess
import sys
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path

from transcribe.billing import verified
from transcribe.config import settings
from transcribe.model import APP, Failure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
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
    for variable in tuple(os.environ):
        if variable.startswith("MODAL_"):
            del os.environ[variable]
    os.environ["MODAL_PROFILE"] = args.profile
    from transcribe.provider import ModalAccount

    route = next((w for w in settings().workspace if w.profile == args.profile), None)
    if not route or not verified(route.verified_on, datetime.now(UTC).date()):
        raise Failure("check the $0 spend limit before enrolling this profile", 77)

    async def check():
        async with AsyncExitStack() as lifetime:
            account = await ModalAccount.connect(route, lifetime, app_name=args.app)
            return await account.remaining()

    credit = asyncio.run(check())
    print(f"{route.name} has ${credit:.2f} in estimated Starter credit", flush=True)
    if credit < 2:
        raise Failure("insufficient deployment headroom", 75)
    if args.check:
        return
    root = Path(__file__).resolve().parents[1]
    for folder in ("ocr", "speech"):
        subprocess.run(
            [
                "uv",
                "lock",
                "--check",
                "--offline",
                "--project",
                root / "workers" / folder,
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "deploy",
            "--profile",
            route.profile,
            "--env",
            "main",
            "--name",
            args.app,
            "workers/app.py",
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Failure as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(exc.code)
