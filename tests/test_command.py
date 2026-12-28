"""The command with a stand-in for the helper. Runs on all three computers."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from transcribe.cli import GREETING

LINES = bytes(range(11, 256)) * 9 + b"\n"
HELPER = f"""
LINES = {LINES!r}
"""
HELPER += """
import contextlib, hashlib, json, os, sys
plan = json.loads(os.environ["PLAN"])
if plan["reads"]:
    given = hashlib.sha256(sys.stdin.buffer.read()).hexdigest()
else:
    given = None
with open(plan["note"], "w") as note:
    json.dump([sys.argv[1:], given], note)
sys.stdout.buffer.write(bytes.fromhex(plan["says"]))
sys.stdout.buffer.flush()
with contextlib.suppress(BrokenPipeError):
    for _ in range(plan["pages"]):
        sys.stdout.buffer.write(LINES * 500)
    sys.stdout.buffer.write(bytes.fromhex(plan["last"]))
    sys.stdout.buffer.flush()
os._exit(plan["code"]) if plan["code"] >= 0 else os.abort()
"""
START = """
import sys
from transcribe import cli
cli.HELPER = [sys.executable, sys.argv.pop(1)]
sys.exit(cli.main())
"""


def prepare(home: Path, *arguments: str, **plan) -> tuple[list, dict[str, str]]:
    """The command line and environment, with a helper that does what is planned."""
    (home / "helper.py").write_text(HELPER)
    plan = {
        "reads": True,
        "says": GREETING.hex(),
        "pages": 0,
        "last": "",
        "code": 0,
    } | plan
    plan["note"] = str(home / "note")
    homes = {"HOME": str(home), "USERPROFILE": str(home)}
    start = [sys.executable, "-c", START, home / "helper.py", *arguments]
    return start, os.environ | homes | {"PLAN": json.dumps(plan)}


@pytest.fixture
def command(tmp_path):
    def command(*arguments, given=b"", **plan):
        start, env = prepare(tmp_path, *arguments, **plan)
        done = subprocess.run(
            start, input=given, env=env, cwd=tmp_path, capture_output=True, check=False
        )
        note = tmp_path / "note"
        return done, json.loads(note.read_text()) if note.exists() else None

    return command


@pytest.mark.parametrize("reads", [True, False])
@pytest.mark.parametrize("piped", [True, False])
def test_file_and_text_arrive_unchanged(reads, piped, command, tmp_path):
    data = os.urandom(3_000_000)
    (tmp_path / "a file.pdf").write_bytes(data)
    name, given = ("-", data) if piped else ("a file.pdf", b"")
    done, (arguments, received) = command(
        name, "--jsonl", given=given, reads=reads, pages=9
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert done.stdout == LINES * 500 * 9
    digest = hashlib.sha256(data).hexdigest()
    assert arguments == [digest, "--jsonl"]
    assert received == (digest if reads else None)


@pytest.mark.parametrize("code", [0, 1, 2, 75, 77])
def test_exit_codes(code, command, tmp_path):
    (tmp_path / "file").write_bytes(b"x")
    done, _ = command("file", code=code)
    assert done.returncode == code


@pytest.mark.parametrize("code", [127, 255, -1])
def test_lost_connection(code, command, tmp_path):
    """What was written until then has no half line or half record at its end."""
    (tmp_path / "file").write_bytes(b"x")
    done, _ = command("file", pages=2, last=b'{"text": "la fun'.hex(), code=code)
    assert (done.returncode, done.stdout) == (75, LINES * 500 * 2)


@pytest.mark.parametrize("says", [b"", b"trans", "Non c'è\r\n".encode("utf-16-le")])
def test_no_answer(says, command, tmp_path):
    """What wsl.exe says when WSL fails is not part of the text."""
    (tmp_path / "file").write_bytes(b"x")
    done, _ = command("file", says=says.hex(), code=1)
    assert (done.returncode, done.stdout) == (75, b"")
    assert says[:1] in done.stderr


def test_refused_before_anything_is_sent(command, tmp_path):
    (tmp_path / "file").write_bytes(b"x")
    config = tmp_path / ".config/transcribe/config.toml"
    config.parent.mkdir(parents=True)
    where = json.dumps(str(tmp_path))
    config.write_text(f"[[rule]]\npath = {where}\nallow = []\n")
    for name in ("file", "-"):
        done, note = command(name, given=b"x")
        assert (done.returncode, done.stdout, note) == (77, b"", None)
    config.write_text(f'[[rule]]\npath = {where}\nallow = ["two", "one"]\n')
    _, (arguments, _) = command("file", "--pages", "3,1-2")
    assert arguments[1:] == ["--pages", "3,1-2", "--allow", "one,two"]


def test_wrong_use(command, tmp_path):
    (tmp_path / "file").write_bytes(b"x")
    for arguments in (
        ["no file"],
        ["."],
        ["file", "--pages", "one"],
        ["file", "--lang", "fr"],
    ):
        done, note = command(*arguments)
        assert (done.returncode, done.stdout, note) == (2, b"", None)


def test_reader_has_enough(tmp_path):
    """As with | head: the command ends, without waiting for the rest."""
    (tmp_path / "file").write_bytes(b"x")
    start, env = prepare(tmp_path, str(tmp_path / "file"), pages=10**9)
    pipe = subprocess.PIPE
    with subprocess.Popen(start, env=env, stdout=pipe, stderr=pipe) as running:
        assert running.stdout is not None and running.stderr is not None
        assert running.stdout.read(10) == LINES[:10]
        running.stdout.close()
        assert running.stderr.read() == b""
    assert running.returncode == 1
