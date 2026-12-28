"""The installed program, as an agent uses it. Only Modal is a stand-in."""

import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests import marks

ROOT = Path(__file__).parents[1]
PAGES = [marks.mark(n) for n in range(40, 60)]


@pytest.fixture(scope="session")
def programs(tmp_path_factory):
    """The wheel, installed like on WSL and like on the other two computers."""
    (wheel,) = (ROOT / "dist").glob("*.whl")
    folder = tmp_path_factory.mktemp("installed")
    names = subprocess.check_output(
        ["uv", "export", "-q", "--locked", "--no-dev", "--extra", "host"]
        + ["--no-emit-project", "--no-hashes"],
        cwd=ROOT,
    )
    (folder / "versions").write_bytes(names)
    for name, what in (("wsl", f"{wheel}[host]"), ("mac", str(wheel))):
        python = folder / name / "bin/python"
        subprocess.run(["uv", "venv", "-q", folder / name], check=True)
        install = ["uv", "pip", "install", "-q", "--python", python, "-c"]
        subprocess.run([*install, folder / "versions", what], check=True)
    return folder


class Computer:
    """A home folder with some files, and the program on its path."""

    def __init__(self, home: Path, modal, programs: Path):
        self.home = home
        self.modal = modal
        self.env = os.environ | modal.set_up(home)
        self.env["PATH"] = f"{programs}/wsl/bin:{os.environ['PATH']}"
        self.programs = programs
        marks.pdf(home / "book.pdf", PAGES)
        marks.page(marks.mark(7)).save(home / "photo.png")
        marks.recording(home / "talk.m4a", [(1, 500), (4, 900)], 6)

    def start(self, command: str) -> subprocess.Popen[bytes]:
        pipe = subprocess.PIPE
        return subprocess.Popen(
            ["bash", "-o", "pipefail", "-c", command],
            cwd=self.home,
            env=self.env,
            stdout=pipe,
            stderr=pipe,
            start_new_session=True,
        )

    def run(self, command: str) -> tuple[int, str, str]:
        running = self.start(command)
        text, trouble = running.communicate()
        return running.returncode, text.decode(), trouble.decode()

    def pages_sent(self) -> list[str]:
        units = [call.unit["data"] for call in self.modal.calls]
        return [hashlib.sha256(unit).hexdigest() for unit in units]


@pytest.fixture
def computer(tmp_path, modal, programs):
    return Computer(tmp_path, modal, programs)


def book(numbers=range(1, 21)) -> str:
    return "".join(f"## Page {n}\n\nmark {PAGES[n - 1]}\n\n" for n in numbers)


def test_book(computer):
    assert computer.run("transcribe --pages 5,2-3 book.pdf") == (0, book([2, 3, 5]), "")
    assert computer.run("transcribe book.pdf") == (0, book(), "")
    sent = computer.pages_sent()
    assert len(sent) == len(set(sent)) == 20
    # Saved text needs no Modal, and does not depend on the name or the format.
    before = len(computer.modal.requests)
    assert computer.run("cp book.pdf b; transcribe - < b") == (0, book(), "")
    code, text, _ = computer.run("transcribe --jsonl book.pdf")
    records = [json.loads(line) for line in text.splitlines()]
    assert [r["text"] for r in records] == [f"mark {number}" for number in PAGES]
    assert [r["page"] for r in records] == list(range(1, 21))
    assert (code, len(computer.modal.requests)) == (0, before)


def test_photo_and_recording(computer):
    assert computer.run("cat photo.png | transcribe -") == (
        0,
        f"mark {marks.mark(7)}\n\n",
        "",
    )
    said = "[00:00:01] beep 500\n[00:00:04] beep 900\n"
    assert computer.run("transcribe talk.m4a") == (0, said, "")
    assert [call.unit["lang"] for call in computer.modal.calls] == [None, None]
    assert computer.run("transcribe --lang es talk.m4a") == (0, said, "")
    assert computer.modal.calls[-1].unit["lang"] == "es"
    assert [call.worker for call in computer.modal.calls] == ["OCR", "Speech", "Speech"]


def test_together(computer):
    """One of them comes from a project that may only send work to the other workspace."""
    computer.modal.seconds = 0.5
    (computer.home / "limited").mkdir()
    rule = '[[rule]]\npath = "~/limited"\nallow = ["two"]\n'
    computer.modal.set_up(computer.home, rule)
    ranges = ["1-12", "8-20", "1-20", "8-20"]
    places = [".", ".", "limited", "."]
    running = [
        computer.start(f"cd {place}; transcribe --pages {pages} ~/book.pdf")
        for place, pages in zip(places, ranges, strict=True)
    ]
    for pages, command in zip(ranges, running, strict=True):
        first, last = map(int, pages.split("-"))
        text, _ = command.communicate()
        assert (command.returncode, text.decode()) == (0, book(range(first, last + 1)))
    sent = computer.pages_sent()
    assert len(sent) == len(set(sent)) == 20


def test_killed(computer):
    """The next command picks up what is at Modal, and what it still said is right."""
    computer.modal.seconds = 1
    running = computer.start("transcribe book.pdf")
    while len(computer.modal.calls) < 6:
        time.sleep(0.01)
    os.killpg(running.pid, signal.SIGKILL)
    text, _ = running.communicate()
    assert book().startswith(text.decode())
    assert computer.run("transcribe book.pdf") == (0, book(), "")
    sent = computer.pages_sent()
    # At most the page whose number was on its way back is sent again.
    assert len(set(sent)) == 20 and len(sent) <= 21


def test_enough_for_head(computer):
    assert computer.run("transcribe book.pdf | head -1") == (1, "## Page 1\n", "")


def test_from_the_mac(computer):
    """Its client has no other packages, and reaches WSL with ssh."""
    (computer.home / ".local/bin").mkdir(parents=True)
    helper = computer.programs / "wsl/bin/transcribe-host"
    (computer.home / ".local/bin/transcribe-host").symlink_to(helper)
    (computer.home / "bin").mkdir()
    ssh = computer.home / "bin/ssh"
    ssh.write_text('#!/bin/sh\n[ "$1" = wsl ] && shift && cd && exec sh -c "$*"\n')
    ssh.chmod(0o755)
    start = (
        "import sys; sys.platform = 'darwin'; from transcribe.cli import main; main()"
    )
    python = computer.programs / "mac/bin/python"
    mac = f'PATH="$HOME/bin:$PATH" {python} -c "{start}"'
    assert computer.run(f"{mac} --pages 1-3 book.pdf") == (0, book([1, 2, 3]), "")
    assert computer.run("transcribe --pages 1-3 book.pdf") == (0, book([1, 2, 3]), "")
    assert len(computer.modal.calls) == 3


def test_failed_and_forgotten_work(computer):
    working = computer.modal.model

    def fail(call):
        data = working(call)
        if str(PAGES[2]) in data["html"]:
            return {"error": "the model repeated itself without end"}
        return data

    computer.modal.model = fail
    code, text, trouble = computer.run("transcribe book.pdf")
    assert (code, text) == (1, book([1, 2]))
    assert "page 3" in trouble and "without end" in trouble

    computer.modal.model = lambda call: MemoryError("the GPU is full")
    code, text, trouble = computer.run("transcribe photo.png")
    assert (code, text) == (1, "") and "the GPU is full" in trouble

    # What failed then, or was finished so long ago that it is gone, runs again.
    computer.modal.model = working
    assert computer.run("transcribe book.pdf")[:2] == (0, book())
    code, _, _ = computer.run("transcribe photo.png")
    assert code == 0


def test_forbidden(computer):
    """Also when the text is saved already."""
    assert computer.run("transcribe photo.png")[0] == 0
    before = len(computer.modal.requests)
    computer.modal.set_up(computer.home, '[[rule]]\npath = "~"\nallow = []\n')
    for command in ("transcribe photo.png", "transcribe - < photo.png"):
        code, text, trouble = computer.run(command)
        assert (code, text) == (77, "") and "rule" in trouble
    assert len(computer.modal.requests) == before
