import argparse
import hashlib
import io
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import IO, NoReturn

from pydantic import ValidationError

from . import media, render
from .config import Settings, settings
from .model import Failure, Request, Speech, validate_result
from .wire import (
    MAX_MEDIA,
    V2_ACK_BATCH,
    V2_CREDIT_WINDOW,
    Error,
    Need,
    decode_message,
    receive,
    receive_hello,
    send,
    send_v2_ack,
    send_v2_media,
)

WAIT_EXIT_SECONDS = 20.0
WAIT_CLOSE_SECONDS = 5.0
WAIT_TERM_SECONDS = 60.0


def _package_version() -> str:
    try:
        return version("transcribe-filter")
    except PackageNotFoundError:
        return "0.0.0"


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
    digest = hashlib.sha256()
    with path.open("xb") as out:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            out.write(chunk)
    if path.stat().st_size == 0:
        raise Failure("empty input", 2)
    return digest.hexdigest()


def _raise_host_write_error(
    exc: OSError, reader: IO[bytes] | None, protocol: int
) -> NoReturn:
    if reader is not None:
        found: Error | None = None
        with suppress(Failure, ValidationError, OSError):
            while True:
                pending = decode_message(receive(reader), protocol=protocol)
                if isinstance(pending, Error):
                    found = pending
                    break
        if found is not None:
            raise Failure(found.message, found.code) from exc
    raise Failure("helper closed its input", 75) from exc


def send_to_host(
    writer: IO[bytes],
    data: bytes,
    reader: IO[bytes] | None = None,
    *,
    protocol: int = 1,
) -> None:
    try:
        send(writer, data)
    except (BrokenPipeError, OSError) as exc:
        _raise_host_write_error(exc, reader, protocol)


class _V2OutputWriter:
    def __init__(
        self,
        writer: IO[bytes],
        write_lock: threading.Lock,
        credits_needed: int,
    ) -> None:
        self._writer = writer
        self._write_lock = write_lock
        self._credits_needed = credits_needed
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=V2_CREDIT_WINDOW)
        self._error: BaseException | None = None
        self._overflow = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="transcribe-stdout-writer", daemon=True
        )
        self._thread.start()

    def _send_credits(self, count: int) -> None:
        with self._write_lock, suppress(BrokenPipeError, OSError):
            send_v2_ack(self._writer, count)

    def _run(self) -> None:
        credits_sent = 0
        unacked = 0
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                if item:
                    sys.stdout.buffer.write(item)
                    sys.stdout.buffer.flush()
                if credits_sent < self._credits_needed:
                    unacked += 1
                    remaining = self._credits_needed - credits_sent
                    if (
                        unacked >= V2_ACK_BATCH
                        or unacked >= remaining
                        or self._queue.empty()
                    ):
                        batch = min(unacked, remaining)
                        self._send_credits(batch)
                        credits_sent += batch
                        unacked -= batch
        except (OSError, Failure, ValueError) as exc:
            self._error = exc
            with (
                self._write_lock,
                suppress(OSError, io.UnsupportedOperation, AttributeError),
            ):
                self._writer.fileno()
                self._writer.close()

    def check_error(self) -> None:
        if self._error is not None:
            raise self._error

    def submit(self, output: bytes) -> None:
        self.check_error()
        try:
            self._queue.put_nowait(output)
        except queue.Full as exc:
            self._overflow = True
            raise Failure("helper exceeded credit window") from exc

    def _drain_pending(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def close(self, *, drain: bool, drain_timeout: float | None = None) -> None:
        effective_drain = drain and not self._overflow and self._error is None
        deadline = (
            None
            if (not effective_drain or drain_timeout is None)
            else time.monotonic() + drain_timeout
        )
        if not self._closed:
            self._closed = True
            if not effective_drain:
                self._drain_pending()
            while self._thread.is_alive():
                wait_s = 0.05
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        self._drain_pending()
                        with suppress(queue.Full):
                            self._queue.put_nowait(None)
                        break
                    wait_s = min(wait_s, rem)
                try:
                    self._queue.put(None, timeout=wait_s)
                    break
                except queue.Full:
                    if not effective_drain:
                        self._drain_pending()
        if effective_drain:
            if deadline is None:
                self._thread.join()
            else:
                self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
                if self._thread.is_alive():
                    self._drain_pending()
        else:
            self._thread.join(timeout=0.05)


def _run_exchange(
    request: Request,
    path: Path,
    jsonl: bool,
    reader: IO[bytes],
    writer: IO[bytes],
    protocol: int,
    write_lock: threading.Lock,
    out_writer: _V2OutputWriter | None,
) -> None:
    pages = set(request.pages)
    for page in request.pages:
        while True:
            if out_writer is not None:
                out_writer.check_error()
            try:
                raw = receive(reader)
            except Failure:
                if out_writer is not None:
                    out_writer.check_error()
                raise
            if out_writer is not None:
                out_writer.check_error()
            event = decode_message(raw, protocol=protocol)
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
                if protocol == 2:
                    if out_writer is not None:
                        out_writer.check_error()
                    try:
                        with write_lock:
                            send_v2_media(writer, event.page, data)
                    except (BrokenPipeError, OSError) as exc:
                        if out_writer is not None:
                            out_writer.check_error()
                        _raise_host_write_error(exc, reader, protocol)
                else:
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
                is_white=partial(media.is_white, path, request, page),
            ).encode("utf-8")
            if out_writer is not None:
                out_writer.submit(output)
            else:
                sys.stdout.buffer.write(output)
                sys.stdout.buffer.flush()
                send_to_host(writer, b"", reader)
            break


def exchange(
    request: Request, path: Path, jsonl: bool, reader: IO[bytes], writer: IO[bytes]
) -> None:
    hello = receive_hello(reader)
    protocol = min(request.protocol, hello.protocol)
    wire_request = (
        request
        if request.protocol == protocol
        else request.model_copy(update={"protocol": protocol})
    )
    send_to_host(
        writer, wire_request.model_dump_json().encode(), reader, protocol=protocol
    )
    write_lock = threading.Lock()
    out_writer = (
        _V2OutputWriter(
            writer,
            write_lock,
            max(0, len(request.pages) - V2_CREDIT_WINDOW),
        )
        if protocol == 2
        else None
    )
    completed = False
    interrupted = False
    try:
        _run_exchange(
            request, path, jsonl, reader, writer, protocol, write_lock, out_writer
        )
        completed = True
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        if out_writer is not None:
            out_writer.close(
                drain=not interrupted,
                drain_timeout=None if completed else 0.25,
            )
    if out_writer is not None:
        out_writer.check_error()


def transcribe(args: argparse.Namespace, *, command: list[str] | None = None) -> None:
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
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_package_version()}",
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
