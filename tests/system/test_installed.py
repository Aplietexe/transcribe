import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from transcribe.model import Request

pytestmark = pytest.mark.timeout(180)


@pytest.fixture(scope="session")
def executable(tmp_path_factory):
    from importlib.metadata import version

    wheel = (
        Path("dist")
        / f"transcribe_filter-{version('transcribe-filter')}-py3-none-any.whl"
    )
    assert wheel.is_file(), "Run uv build --wheel first"
    prefix = tmp_path_factory.mktemp("installation")
    subprocess.run(
        ["uv", "venv", "--no-project", "--python", sys.executable, str(prefix)],
        check=True,
    )
    python = prefix / "bin/python"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--offline",
            "--python",
            str(python),
            str(wheel.absolute()),
        ],
        check=True,
    )
    module = subprocess.check_output(
        [python, "-I", "-c", "import transcribe; print(transcribe.__file__)"],
        text=True,
        cwd=prefix,
    )
    assert Path(module.strip()).is_relative_to(prefix)
    return prefix / "bin/transcribe"


@pytest.fixture
def invoke(executable, tmp_path):
    def call(*args, data=None):
        env = {
            "HOME": str(tmp_path),
            "PATH": os.environ["PATH"],
            "LANG": "C",
            "PYTHONUTF8": "1",
        }
        return subprocess.run(
            [executable, *args],
            input=data,
            capture_output=True,
            cwd=tmp_path,
            env=env,
            timeout=90,
            check=False,
        )

    return call


@pytest.fixture
def book(tmp_path):
    pdf = tmp_path / "á course"
    images = [Image.new("RGB", (100, 90), color) for color in ("red", "white", "green")]
    images[0].save(pdf, format="PDF", save_all=True, append_images=images[1:])
    req = Request(
        protocol=1,
        digest=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        kind="pdf",
        pages=(1, 2, 3),
    )
    for page, text in enumerate(("primera edición", "", "third"), 1):
        key = req.key(page)
        root = tmp_path / ".cache" / "transcribe" / key[:2]
        root.mkdir(parents=True, exist_ok=True)
        raw = f"<div data-label='Text'><p>{text}</p></div>"
        (root / (key + ".json")).write_text(
            json.dumps(
                {
                    "key": key,
                    "result": {
                        "html": raw,
                        "width": 420,
                        "height": 380,
                        "warnings": [],
                    },
                }
            )
        )
    return pdf


def test_pipes_and_format_change(invoke, book):
    out = invoke("--pages", "3,1-2,2", book)
    assert out.returncode == 0, out.stderr
    headers = subprocess.check_output(["rg", "^## Page"], input=out.stdout)
    assert headers.splitlines() == [b"## Page 1", b"## Page 2", b"## Page 3"]
    assert "primera edición" in out.stdout.decode()
    records = invoke("--jsonl", "--pages", "1,3", "-", data=book.read_bytes())
    assert records.returncode == 0, records.stderr
    pages = subprocess.check_output(["jq", "-c", ".page"], input=records.stdout)
    assert pages.splitlines() == [b"1", b"3"]
    assert len(records.stdout.splitlines()) == 2


def test_partial_and_missing_grant(invoke, book, tmp_path):
    req = Request(
        protocol=1,
        digest=hashlib.sha256(book.read_bytes()).hexdigest(),
        kind="pdf",
        pages=(2,),
    )
    (
        tmp_path / ".cache" / "transcribe" / req.key(2)[:2] / (req.key(2) + ".json")
    ).unlink()
    result = invoke(book)
    assert result.returncode == 77, result.stderr
    assert b"## Page 1" in result.stdout and b"## Page 3" not in result.stdout
    assert b"unit 2" in result.stderr


def test_denied_even_on_hit(invoke, book, tmp_path):
    folder = tmp_path / ".config" / "transcribe"
    folder.mkdir(parents=True)
    (folder / "config.toml").write_text('[[rule]]\npath = "~"\nallow = []\n')
    result = invoke(book)
    assert result.returncode == 77 and result.stdout == b""
    assert b"policy" in result.stderr


@pytest.mark.parametrize("args", [["--lang", "es"], ["--pages", "0"], ["--pages", "4"]])
def test_bad_options(invoke, book, args):
    result = invoke(*args, book)
    assert result.returncode == 2 and not result.stdout and result.stderr


def test_broken_pipe(executable, book, tmp_path, invoke):
    read, write = os.pipe()
    os.close(read)
    try:
        result = subprocess.run(
            [executable, book],
            stdout=write,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            timeout=90,
            check=False,
        )
    finally:
        os.close(write)
    assert result.returncode != 0 and b"Traceback" not in result.stderr
    assert invoke(book).returncode == 0


def test_blank_picture_caption_checked_against_real_pixels(invoke, book, tmp_path):
    raw = '<div data-label="Image"><img alt="White page"/>A blank white page</div>'
    request = Request(
        protocol=1,
        digest=hashlib.sha256(book.read_bytes()).hexdigest(),
        kind="pdf",
        pages=(1, 2),
    )
    for page in request.pages:
        key = request.key(page)
        path = tmp_path / ".cache" / "transcribe" / key[:2] / (key + ".json")
        row = json.loads(path.read_bytes())
        row["result"]["html"] = raw
        path.write_text(json.dumps(row))
    text = invoke("--pages", "1-2", book)
    assert text.returncode == 0, text.stderr
    left, right = text.stdout.decode().split("## Page 2")
    assert "blank white page" in left and not right.strip()
    structured = invoke("--pages", "2", "--jsonl", book)
    record = json.loads(structured.stdout)
    assert record["text"] == "" and record["html"] == raw
