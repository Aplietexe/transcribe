from __future__ import annotations

import argparse
import os
import sys
from contextlib import suppress
from functools import partial
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from .config import Settings
    from .model import Request

WAIT_EXIT_SECONDS = 20.0
WAIT_CLOSE_SECONDS = 5.0
WAIT_TERM_SECONDS = 60.0


def _package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("transcribe-filter")
    except PackageNotFoundError:
        return "0.0.0"


class _VersionAction(argparse.Action):
    def __init__(
        self,
        option_strings: list[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str = "show program's version number and exit",
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            default=default,
            nargs=0,
            help=help,
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        print(f"{parser.prog} {_package_version()}")
        parser.exit(0)


def _is_white(path: Path, request: Request, page: int) -> bool:
    from . import media

    return media.is_white(path, request, page)


def helper_command(cfg: Settings, platform: str = sys.platform) -> list[str]:
    if cfg.host == "local":
        return [sys.executable, "-I", "-m", "transcribe.host"]
    if platform == "win32":
        return [
            "wsl.exe",
            "--distribution",
            cfg.wsl_distribution,
            "--cd",
            "~",
            "--exec",
            ".local/bin/transcribe-host",
        ]
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=20",
        "wsl",
        "~/.local/bin/transcribe-host",
    ]


def snapshot(source: IO[bytes], path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("xb") as out:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            out.write(chunk)
    if path.stat().st_size == 0:
        from .model import Failure

        raise Failure("empty input", 2)
    return digest.hexdigest()


def send_to_host(
    writer: IO[bytes], data: bytes, reader: IO[bytes] | None = None
) -> None:
    from .wire import send

    try:
        send(writer, data)
    except (BrokenPipeError, OSError) as exc:
        from pydantic import ValidationError

        from .model import Failure
        from .wire import Error, message, receive

        if reader is not None:
            pending = None
            with suppress(Failure, ValidationError, OSError):
                pending = message.validate_json(receive(reader))
            if isinstance(pending, Error):
                raise Failure(pending.message, pending.code) from exc
        raise Failure("helper closed its input", 75) from exc


def exchange(
    request: Request, path: Path, jsonl: bool, reader: IO[bytes], writer: IO[bytes]
) -> None:
    from . import render
    from .model import Failure, Speech, validate_result
    from .wire import MAX_MEDIA, Error, Need, message, receive, receive_hello

    receive_hello(reader)
    send_to_host(writer, request.model_dump_json().encode(), reader)
    pages = set(request.pages)
    for page in request.pages:
        while True:
            event = message.validate_json(receive(reader))
            if isinstance(event, Error):
                raise Failure(event.message, event.code)
            if isinstance(event, Need):
                if event.page not in pages:
                    raise Failure("unexpected request for media")
                pages.remove(event.page)
                unit = f"page {event.page}" if request.kind == "pdf" else request.kind
                print(
                    f"transcribe: preparing {unit} for recognition",
                    file=sys.stderr,
                    flush=True,
                )
                from . import media

                data = media.payload(path, request, event.page)
                if not 0 < len(data) <= MAX_MEDIA:
                    raise Failure("media payload is empty or exceeds 1 GiB", 2)
                send_to_host(writer, data, reader)
                del data
                continue
            if event.page != page:
                raise Failure("helper returned units out of order")
            validate_result(request, event.result)
            if isinstance(event.result, Speech):
                for warning in event.result.warnings:
                    print(f"transcribe: {warning}", file=sys.stderr)
            output = render.render(
                request,
                page,
                event.result,
                jsonl,
                is_white=partial(_is_white, path, request, page),
            ).encode("utf-8")
            sys.stdout.buffer.write(output)
            sys.stdout.buffer.flush()
            send_to_host(writer, b"", reader)
            break


def transcribe(args: argparse.Namespace, *, command: list[str] | None = None) -> None:
    import subprocess
    import tempfile
    from pathlib import Path

    from .config import settings
    from .model import Failure

    cfg = settings()
    source = None if args.file == "-" else Path(args.file)
    scope = cfg.scope(source)
    with tempfile.TemporaryDirectory(
        prefix="transcribe-", ignore_cleanup_errors=sys.platform == "win32"
    ) as folder:
        path = Path(folder) / "input"
        if source is None:
            digest = snapshot(sys.stdin.buffer, path)
        else:
            if not source.is_file():
                raise Failure("expected an existing local file or '-' for stdin", 2)
            with source.open("rb") as f:
                digest = snapshot(f, path)
        from . import media

        request = media.prepare(path, digest, args.pages, args.lang, scope)
        launch = command if command is not None else helper_command(cfg)
        try:
            p = subprocess.Popen(
                launch,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=os.name == "posix",
            )
        except OSError as e:
            raise Failure("cannot start the WSL helper", 75) from e
        with p:
            assert p.stdin is not None and p.stdout is not None
            completed = False
            try:
                exchange(request, path, args.jsonl, p.stdout, p.stdin)
                completed = True
                try:
                    code = p.wait(timeout=WAIT_EXIT_SECONDS)
                except subprocess.TimeoutExpired:
                    print(
                        "transcribe: warning: WSL helper slow to close after output",
                        file=sys.stderr,
                    )
                else:
                    if code:
                        print(
                            f"transcribe: warning: WSL helper exited {code} after output",
                            file=sys.stderr,
                        )
            finally:
                if p.poll() is None:
                    p.stdout.close()
                    with suppress(BrokenPipeError, OSError):
                        p.stdin.close()
                    try:
                        p.wait(timeout=WAIT_CLOSE_SECONDS)
                    except subprocess.TimeoutExpired:
                        p.terminate()
                        try:
                            p.wait(timeout=WAIT_TERM_SECONDS)
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait(timeout=5)
                if completed and p.poll() is None:
                    p.kill()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write a searchable transcript to stdout.", allow_abbrev=False
    )
    parser.add_argument("--version", action=_VersionAction)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pages", metavar="RANGE", help="PDF pages, for example 2,5-8")
    group.add_argument("--lang", choices=("auto", "es", "en"), help="speech language")
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="emit versioned records with layout or word times",
    )
    parser.add_argument(
        "file", metavar="FILE", help="one PDF, image, recording, or - for stdin"
    )
    args = parser.parse_args()
    import subprocess

    from pydantic import ValidationError

    from .model import Failure

    try:
        transcribe(args)
    except Failure as e:
        print(f"transcribe: {e}", file=sys.stderr)
        return e.code
    except BrokenPipeError:
        with open(os.devnull, "wb") as devnull:
            os.dup2(devnull.fileno(), sys.stdout.fileno())
        return 1
    except KeyboardInterrupt:
        return 130
    except (OSError, ValidationError, subprocess.SubprocessError) as e:
        print(f"transcribe: {e}", file=sys.stderr)
        return 1
    return 0
