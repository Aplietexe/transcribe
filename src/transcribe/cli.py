import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import IO

from pydantic import ValidationError

from . import media, render
from .config import settings
from .model import Failure, Request, Speech
from .wire import MAX_MEDIA, Error, Need, message, receive, send


def snapshot(source: IO[bytes], path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("xb") as out:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            out.write(chunk)
    if path.stat().st_size == 0:
        raise Failure("empty input", 2)
    return digest.hexdigest()


def send_to_host(writer: IO[bytes], data: bytes) -> None:
    try:
        send(writer, data)
    except BrokenPipeError as exc:
        raise Failure("helper closed its input", 75) from exc


def exchange(
    request: Request, path: Path, jsonl: bool, reader: IO[bytes], writer: IO[bytes]
) -> None:
    send_to_host(writer, request.model_dump_json().encode())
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
                data = media.payload(path, request, event.page)
                if not 0 < len(data) <= MAX_MEDIA:
                    raise Failure("media payload is empty or exceeds 1 GiB", 2)
                send_to_host(writer, data)
                del data
                continue
            if event.page != page:
                raise Failure("helper returned units out of order")
            if isinstance(event.result, Speech):
                for warning in event.result.warnings:
                    print(f"transcribe: {warning}", file=sys.stderr)
            output = render.render(
                request,
                page,
                event.result,
                jsonl,
                is_white=partial(media.is_white, path, request, page),
            ).encode("utf-8")
            sys.stdout.buffer.write(output)
            sys.stdout.buffer.flush()
            send_to_host(writer, b"")
            break


def transcribe(args: argparse.Namespace) -> None:
    cfg = settings()
    source = None if args.file == "-" else Path(args.file)
    scope = cfg.scope(source)
    with tempfile.TemporaryDirectory(prefix="transcribe-") as folder:
        path = Path(folder) / "input"
        if source is None:
            digest = snapshot(sys.stdin.buffer, path)
        else:
            if not source.is_file():
                raise Failure("expected an existing local file or '-' for stdin", 2)
            with source.open("rb") as f:
                digest = snapshot(f, path)
        request = media.prepare(path, digest, args.pages, args.lang, scope)
        if cfg.host == "local":
            command = [sys.executable, "-I", "-m", "transcribe.host"]
        elif sys.platform == "win32":
            command = [
                "wsl.exe",
                "--distribution",
                cfg.wsl_distribution,
                "--cd",
                "~",
                "--exec",
                ".local/bin/transcribe-host",
            ]
        else:
            command = [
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
        try:
            p = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=os.name == "posix",
            )
        except OSError as e:
            raise Failure("cannot start the WSL helper", 75) from e
        with p:
            assert p.stdin is not None and p.stdout is not None
            try:
                exchange(request, path, args.jsonl, p.stdout, p.stdin)
                if p.wait(timeout=20):
                    raise Failure("WSL helper exited abnormally", 75)
            finally:
                if p.poll() is None:
                    p.stdout.close()
                    with suppress(BrokenPipeError):
                        p.stdin.close()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.terminate()
                        try:
                            p.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            p.kill()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write a searchable transcript to stdout.", allow_abbrev=False
    )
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
