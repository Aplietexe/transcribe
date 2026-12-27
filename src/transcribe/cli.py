import argparse
import hashlib
import os
import stat
import struct
import subprocess
import sys
import tempfile
from contextlib import suppress
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import IO, TYPE_CHECKING, NoReturn, Self

from pydantic import ValidationError

from .config import Settings, settings
from .model import Failure, Request, Speech, validate_result
from .wire import MAX_MEDIA, Error, Need, message, receive, receive_hello, send

if TYPE_CHECKING:
    import pypdfium2 as pdfium

WAIT_EXIT_SECONDS = 20.0
WAIT_CLOSE_SECONDS = 5.0
WAIT_TERM_SECONDS = 60.0
STREAM_CHUNK = 1024 * 1024
_FICLONE = 0x40049409
_CLONE_NOOWNERCOPY = 0x0002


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


def _regular_source_fd(source: IO[bytes]) -> int | None:
    try:
        fd = source.fileno()
        if source.tell() != 0:
            return None
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        return fd
    except (AttributeError, OSError, ValueError):
        return None


def _try_clonefile(src_fd: int, path: Path) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        fclonefileat = libc.fclonefileat
        fclonefileat.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        fclonefileat.restype = ctypes.c_int
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        dir_fd = os.open(path.parent, flags)
        name = os.fsencode(path.name)
        try:
            return fclonefileat(src_fd, dir_fd, name, _CLONE_NOOWNERCOPY) == 0
        finally:
            os.close(dir_fd)
    except (AttributeError, OSError):
        return False


def _try_ficlone(src_fd: int, dst_fd: int) -> bool:
    if sys.platform != "linux":
        return False
    try:
        import fcntl

        ficlone = getattr(fcntl, "FICLONE", _FICLONE)
        fcntl.ioctl(dst_fd, ficlone, src_fd)
    except OSError:
        return False
    return True


def _hash_stream(stream: IO[bytes]) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while chunk := stream.read(STREAM_CHUNK):
        digest.update(chunk)
        total += len(chunk)
    return digest.hexdigest(), total


def snapshot(source: IO[bytes], path: Path) -> str:
    src_fd = _regular_source_fd(source)
    if src_fd is not None and _try_clonefile(src_fd, path):
        try:
            with path.open("rb") as cloned:
                digest_hex, total = _hash_stream(cloned)
        except OSError:
            with suppress(OSError):
                path.unlink()
        else:
            if total == 0:
                raise Failure("empty input", 2)
            return digest_hex
    with path.open("x+b") as out:
        if src_fd is not None and _try_ficlone(src_fd, out.fileno()):
            out.seek(0)
            digest_hex, total = _hash_stream(out)
            if total == 0:
                raise Failure("empty input", 2)
            return digest_hex
        digest = hashlib.sha256()
        total = 0
        while chunk := source.read(STREAM_CHUNK):
            digest.update(chunk)
            out.write(chunk)
            total += len(chunk)
    if total == 0:
        raise Failure("empty input", 2)
    return digest.hexdigest()


def _raise_host_closed(reader: IO[bytes] | None, exc: BaseException) -> NoReturn:
    if reader is not None:
        pending = None
        with suppress(Failure, ValidationError, OSError):
            pending = message.validate_json(receive(reader))
        if isinstance(pending, Error):
            raise Failure(pending.message, pending.code) from exc
    raise Failure("helper closed its input", 75) from exc


def _write_all(writer: IO[bytes], chunk: bytes) -> None:
    offset = 0
    while offset < len(chunk):
        written = writer.write(chunk if offset == 0 else chunk[offset:])
        if written <= 0:
            raise OSError("short write to helper")
        offset += written


def send_to_host(
    writer: IO[bytes], data: bytes, reader: IO[bytes] | None = None
) -> None:
    try:
        send(writer, data)
    except (BrokenPipeError, OSError) as exc:
        _raise_host_closed(reader, exc)


def send_file_to_host(
    writer: IO[bytes], path: Path, size: int, reader: IO[bytes] | None = None
) -> None:
    if not 0 < size <= MAX_MEDIA:
        raise Failure("media payload is empty or exceeds 1 GiB", 2)
    with path.open("rb") as source:
        try:
            _write_all(writer, struct.pack(">I", size))
        except (BrokenPipeError, OSError) as exc:
            _raise_host_closed(reader, exc)
        sent = 0
        while sent < size:
            chunk = source.read(min(STREAM_CHUNK, size - sent))
            if not chunk:
                raise Failure("interrupted local media read", 1)
            try:
                _write_all(writer, chunk)
            except (BrokenPipeError, OSError) as exc:
                _raise_host_closed(reader, exc)
            sent += len(chunk)
    try:
        writer.flush()
    except (BrokenPipeError, OSError) as exc:
        _raise_host_closed(reader, exc)


class _PdfSession:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._doc: pdfium.PdfDocument | None = None

    def get(self) -> "pdfium.PdfDocument":
        if self._doc is None:
            from . import media

            self._doc = media.open_pdf(self._path, forms=True)
        return self._doc

    def close(self) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _send_media(
    request: Request,
    path: Path,
    page: int,
    writer: IO[bytes],
    reader: IO[bytes],
    *,
    pdf_session: _PdfSession,
    track_index: int | None,
    work_dir: Path | None,
) -> None:
    from . import media

    if request.kind == "speech":
        with tempfile.TemporaryDirectory(
            prefix="transcribe-pcm-",
            dir=work_dir,
            ignore_cleanup_errors=sys.platform == "win32",
        ) as pcm_dir:
            pcm_path = Path(pcm_dir) / "audio.pcm"
            size = media.pcm_file(
                path, pcm_path, track_index=track_index, limit=MAX_MEDIA
            )
            send_file_to_host(writer, pcm_path, size, reader)
        return
    pdf = pdf_session.get() if request.kind == "pdf" else None
    data = media.payload(path, request, page, pdf=pdf)
    if not 0 < len(data) <= MAX_MEDIA:
        raise Failure("media payload is empty or exceeds 1 GiB", 2)
    send_to_host(writer, data, reader)


def _exchange(
    request: Request,
    path: Path,
    jsonl: bool,
    reader: IO[bytes],
    writer: IO[bytes],
    *,
    pdf_session: _PdfSession,
    track_index: int | None,
    work_dir: Path | None,
) -> None:
    def check_white(target_page: int) -> bool:
        from . import media

        pdf = pdf_session.get() if request.kind == "pdf" else None
        return media.is_white(path, request, target_page, pdf=pdf)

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
                _send_media(
                    request,
                    path,
                    event.page,
                    writer,
                    reader,
                    pdf_session=pdf_session,
                    track_index=track_index,
                    work_dir=work_dir,
                )
                continue
            if event.page != page:
                raise Failure("helper returned units out of order")
            validate_result(request, event.result)
            if isinstance(event.result, Speech):
                for warning in event.result.warnings:
                    print(f"transcribe: {warning}", file=sys.stderr)
            from . import render

            output = render.render(
                request,
                page,
                event.result,
                jsonl,
                is_white=partial(check_white, page),
            ).encode("utf-8")
            sys.stdout.buffer.write(output)
            sys.stdout.buffer.flush()
            send_to_host(writer, b"", reader)
            break


def exchange(
    request: Request,
    path: Path,
    jsonl: bool,
    reader: IO[bytes],
    writer: IO[bytes],
    *,
    track_index: int | None = None,
    work_dir: Path | None = None,
) -> None:
    with _PdfSession(path) as pdf_session:
        _exchange(
            request,
            path,
            jsonl,
            reader,
            writer,
            pdf_session=pdf_session,
            track_index=track_index,
            work_dir=work_dir,
        )


def transcribe(args: argparse.Namespace, *, command: list[str] | None = None) -> None:
    cfg = settings()
    source = None if args.file == "-" else Path(args.file)
    scope = cfg.scope(source)
    with tempfile.TemporaryDirectory(
        prefix="transcribe-", ignore_cleanup_errors=sys.platform == "win32"
    ) as folder:
        work_dir = Path(folder)
        path = work_dir / "input"
        if source is None:
            digest = snapshot(sys.stdin.buffer, path)
        else:
            if not source.is_file():
                raise Failure("expected an existing local file or '-' for stdin", 2)
            with source.open("rb") as f:
                digest = snapshot(f, path)
        from . import media

        prepared = media.prepare_media(path, digest, args.pages, args.lang, scope)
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
                exchange(
                    prepared.request,
                    path,
                    args.jsonl,
                    p.stdout,
                    p.stdin,
                    track_index=prepared.track_index,
                    work_dir=work_dir,
                )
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
