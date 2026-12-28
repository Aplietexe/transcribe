"""The command. It checks the project rules and hands the file to the helper on WSL."""

import argparse
import errno
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import IO

from . import Failure, config, exit_code

HELPER = {
    "win32": ["wsl.exe", "--cd", "~", "--exec", ".local/bin/transcribe-host"],
    "darwin": ["ssh", "wsl", ".local/bin/transcribe-host"],
}.get(sys.platform, [sys.executable, "-I", "-m", "transcribe.host"])
# The first thing that the helper writes. When WSL fails, wsl.exe writes why to stdout.
GREETING = b"transcribe\n"


def pages(text: str) -> str:
    if not re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", text, re.ASCII):
        raise argparse.ArgumentTypeError("use page numbers such as 2,5-8")
    return text


def run() -> int:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Write the text of a PDF, image or recording to stdout.",
    )
    parser.add_argument("--pages", type=pages, help="pages of a PDF, for example 2,5-8")
    parser.add_argument("--lang", choices=["en", "es"], help="language of a recording")
    parser.add_argument(
        "--jsonl", action="store_true", help="one JSON record for each page or sentence"
    )
    parser.add_argument("file", metavar="FILE", help="the file, or - for stdin")
    args = parser.parse_args()

    options = []
    if args.pages:
        options += ["--pages", args.pages]
    if args.lang:
        options += ["--lang", args.lang]
    if args.jsonl:
        options += ["--jsonl"]

    rules, _ = config.read()
    if args.file == "-":
        options += allow(config.allowed(rules, None))
        with tempfile.TemporaryFile() as copy:
            shutil.copyfileobj(sys.stdin.buffer, copy)
            return ask(copy, options)
    path = Path(args.file)
    if not path.is_file():
        raise Failure(f"there is no file {path}", 2)
    options += allow(config.allowed(rules, path))
    with path.open("rb") as file:
        return ask(file, options)


def allow(names: set[str] | None) -> list[str]:
    return [] if names is None else ["--allow", ",".join(sorted(names))]


def ask(file: IO[bytes], options: list[str]) -> int:
    digest = hashlib.sha256()
    file.seek(0)
    while part := file.read(2**20):
        digest.update(part)
    file.seek(0)  # The helper reads the file from here, if it needs it.
    command = [*HELPER, digest.hexdigest(), *options]
    with subprocess.Popen(command, stdin=file, stdout=subprocess.PIPE) as helper:
        assert isinstance(helper.stdout, io.BufferedReader)
        try:
            first = helper.stdout.readline()
            if first != GREETING:
                said = (first + helper.stdout.read()).decode(errors="replace")
                said = " ".join(said.replace("\0", "").split())
                raise Failure(f"WSL does not answer. {said}", 75)
            for line in helper.stdout:
                if line.endswith(b"\n"):  # If not, the connection broke in the middle.
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
        except BaseException as error:
            helper.kill()
            # The reader, for example head, has enough. Windows calls that EINVAL.
            if getattr(error, "errno", None) not in (errno.EPIPE, errno.EINVAL):
                raise
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 1
    if helper.returncode not in (0, 1, 2, 75, 77):
        raise Failure("the connection to WSL was lost", 75)
    return helper.returncode


def main() -> int:
    return exit_code(run)
