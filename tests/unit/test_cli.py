import hashlib
import io
import json
import subprocess
import sys
import tomllib
import wave
from importlib.metadata import version as dist_version
from pathlib import Path

import pytest
from PIL import Image

import transcribe
from transcribe.cli import exchange, helper_command, main, send_to_host, snapshot
from transcribe.config import Settings
from transcribe.model import Failure, Request
from transcribe.wire import (
    MAGIC,
    Hello,
    receive,
    receive_hello,
    send,
    send_hello,
)


def replies(*events: dict[object, object], with_hello: bool = True) -> io.BytesIO:
    incoming = io.BytesIO()
    if with_hello:
        send_hello(
            incoming,
            Hello(version="0.1.3", cache_root="/tmp/c", config_path="/tmp/cfg"),
        )
    for event in events:
        send(incoming, json.dumps(event).encode())
    incoming.seek(0)
    return incoming


class ChunkedReader(io.BytesIO):
    """Simulates an unbuffered pipe returning at most `step` bytes per read()."""

    def __init__(self, data: bytes, step: int = 1):
        super().__init__(data)
        self.step = step

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            return super().read()
        return super().read(min(size, self.step))


def test_payload_only_when_requested_and_ack_after_output(tmp_path, capsysbinary):
    path = tmp_path / "photo"
    Image.new("RGBA", (12, 20), "red").save(path, format="PNG")
    req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))
    incoming = replies(
        {"kind": "need", "page": 1},
        {"page": 1, "result": {"width": 12, "height": 20, "html": "<p>á</p>"}},
    )
    output = io.BytesIO()
    exchange(req, path, False, incoming, output)
    output.seek(0)
    assert json.loads(receive(output))["kind"] == "image"
    with Image.open(io.BytesIO(receive(output))) as img:
        assert img.size == (12, 20) and img.getpixel((0, 0)) == (255, 0, 0)
    assert receive(output) == b"" and output.read() == b""
    captured = capsysbinary.readouterr()
    assert captured.out == "á\n".encode()
    assert b"preparing" in captured.err


def test_chunked_unbuffered_reads_reassemble_large_frames():
    payload = bytes(range(256)) * 512  # 128 KiB
    buf = io.BytesIO()
    send_hello(buf, Hello(version="0.1.3", cache_root="/c", config_path="/cfg"))
    send(buf, payload)
    reader = ChunkedReader(buf.getvalue(), step=7)
    hello = receive_hello(reader)
    assert hello.protocol == 1 and hello.version == "0.1.3"
    assert receive(reader) == payload


@pytest.mark.parametrize(
    "raw,snippet",
    [
        (
            "There is no distribution with the supplied name.\r\n".encode("utf-16-le"),
            "no distribution",
        ),
        (b"Welcome to Ubuntu 24.04\n", "Welcome to Ubuntu"),
        (b"", "closed before handshake"),
        (MAGIC + b"\x00\x00\x00\x16" + b'{"kind":"hello","p":2}', "protocol mismatch"),
    ],
)
def test_non_protocol_launcher_output_is_exit_75(raw: bytes, snippet: str):
    with pytest.raises(Failure, match=snippet) as err:
        receive_hello(io.BytesIO(raw))
    assert err.value.code == 75


@pytest.mark.parametrize(
    "event",
    [
        {"kind": "need", "page": 2},
        {"page": 2, "result": {"html": "wrong", "width": 1, "height": 1}},
        {"code": 75, "message": "unavailable"},
        {
            "page": 1,
            "result": {
                "language": "es",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hola", "words": []}],
            },
        },
    ],
)
def test_unselected_or_mismatched_result_never_leaves_client(
    tmp_path, event, capsysbinary
):
    req = Request(protocol=1, digest="2" * 64, kind="pdf", pages=(1,))
    outgoing = io.BytesIO()
    with pytest.raises(Failure) as err:
        exchange(req, tmp_path / "absent", True, replies(event), outgoing)
    assert err.value.code == event.get("code", 1)
    outgoing.seek(0)
    assert json.loads(receive(outgoing))["pages"] == [1]
    assert outgoing.read() == b"" and capsysbinary.readouterr().out == b""


def test_duplicate_need_for_same_page_is_rejected(tmp_path):
    path = tmp_path / "photo"
    Image.new("RGB", (8, 8), "blue").save(path, format="PNG")
    req = Request(protocol=1, digest="2" * 64, kind="image", pages=(1,))
    incoming = replies({"kind": "need", "page": 1}, {"kind": "need", "page": 1})
    with pytest.raises(Failure, match="unexpected request"):
        exchange(req, path, False, incoming, io.BytesIO())


def test_send_to_host_surfaces_queued_error_over_broken_pipe():
    class BrokenWriter(io.BytesIO):
        def write(self, b):
            raise BrokenPipeError

    queued = io.BytesIO()
    send(queued, json.dumps({"message": "policy denied", "code": 77}).encode())
    queued.seek(0)
    with pytest.raises(Failure, match="policy denied") as err:
        send_to_host(BrokenWriter(), b"abc", queued)
    assert err.value.code == 77

    with pytest.raises(Failure, match="closed its input") as err:
        send_to_host(BrokenWriter(), b"abc", io.BytesIO())
    assert err.value.code == 75


def test_client_handles_silence_without_contaminating_stdout(tmp_path, capsysbinary):
    req = Request(protocol=1, digest="3" * 64, kind="speech", pages=(1,))
    incoming = replies(
        {
            "page": 1,
            "result": {
                "language": None,
                "warnings": ["no speech detected"],
                "segments": [],
            },
        }
    )
    exchange(req, tmp_path / "absent", True, incoming, io.BytesIO())
    captured = capsysbinary.readouterr()
    assert captured.out == b"" and b"no speech detected" in captured.err


def test_snapshot_multichunk_and_empty(tmp_path):
    big = b"xyz12345" * (200_000)  # 1.6 MB (> 1 MiB chunk size)
    dest = tmp_path / "snap"
    digest = snapshot(io.BytesIO(big), dest)
    assert digest == hashlib.sha256(big).hexdigest()
    assert dest.read_bytes() == big
    with pytest.raises(Failure, match="empty") as err:
        snapshot(io.BytesIO(b""), tmp_path / "empty")
    assert err.value.code == 2


def test_helper_command_per_platform():
    local = Settings(host="local")
    assert helper_command(local, "linux") == [
        sys.executable,
        "-I",
        "-m",
        "transcribe.host",
    ]
    remote = Settings(host="wsl", wsl_distribution="Ubuntu-24.04")
    assert helper_command(remote, "win32") == [
        "wsl.exe",
        "--distribution",
        "Ubuntu-24.04",
        "--cd",
        "~",
        "--exec",
        ".local/bin/transcribe-host",
    ]
    mac_cmd = helper_command(remote, "darwin")
    assert mac_cmd[:4] == ["ssh", "-T", "-o", "BatchMode=yes"]
    assert mac_cmd[-2:] == ["wsl", "~/.local/bin/transcribe-host"]


@pytest.mark.parametrize("name", [".", "missing", "empty", "https://example.com/a.pdf"])
def test_reject_before_host(tmp_path, name, monkeypatch, capsys):
    cfg_dir = tmp_path / "cfg" / "transcribe"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text('host = "wsl"\n', encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    Path("empty").touch()
    monkeypatch.setattr(sys, "argv", ["transcribe", name])
    assert main() == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err


def test_cli_flags_version_and_mutual_exclusion(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["transcribe", "--version"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 0 and "transcribe" in capsys.readouterr().out

    monkeypatch.setattr(
        sys, "argv", ["transcribe", "--pages", "1", "--lang", "es", "x"]
    )
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2

    monkeypatch.setattr(sys, "argv", ["transcribe", "--pag", "1", "x"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2


def test_package_version_matches_metadata_and_pyproject(monkeypatch, capsys):
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert transcribe.__version__ == dist_version("transcribe-filter") == declared

    monkeypatch.setattr(sys, "argv", ["transcribe", "--version"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 0
    assert capsys.readouterr().out == f"transcribe {transcribe.__version__}\n"


@pytest.mark.parametrize(
    ("argv", "expected_code"),
    [
        (["--help"], 0),
        (["--version"], 0),
        (["--pag", "1", "x"], 2),
    ],
)
def test_cli_fast_paths_do_not_import_heavy_modules(
    argv: list[str], expected_code: int
):
    forbidden = (
        "pydantic",
        "pypdfium2",
        "PIL",
        "bs4",
        "soupsieve",
        "markdownify",
        "modal",
        "importlib.metadata",
        "transcribe.config",
        "transcribe.media",
        "transcribe.render",
        "transcribe.wire",
        "transcribe.model",
    )
    script = (
        "import json, sys\n"
        "from transcribe.cli import main\n"
        f"sys.argv = ['transcribe', *{argv!r}]\n"
        "try:\n"
        "    code = main()\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]\n"
        "print('__RESULT__' + json.dumps({'code': code, 'loaded': loaded}), file=sys.stderr)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    marker = [
        line for line in proc.stderr.splitlines() if line.startswith("__RESULT__")
    ]
    assert len(marker) == 1, proc.stderr
    info = json.loads(marker[0].removeprefix("__RESULT__"))
    assert info["code"] == expected_code
    assert info["loaded"] == []
    if argv == ["--version"]:
        assert proc.stdout == f"transcribe {transcribe.__version__}\n"


def test_speech_and_image_paths_defer_unused_media_and_html_deps(tmp_path):
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes(16000 * 2 // 5))

    photo = tmp_path / "photo.png"
    Image.new("RGB", (8, 8), "red").save(photo, format="PNG")

    pdf = tmp_path / "doc.pdf"
    Image.new("RGB", (8, 8), "blue").save(pdf, format="PDF")

    speech_script = (
        "import io, json, sys\n"
        "from pathlib import Path\n"
        "from transcribe import cli, media, render\n"
        "from transcribe.model import Segment, Speech, Word\n"
        "from transcribe.wire import Hello, send, send_hello\n"
        f"wav = Path({str(wav)!r})\n"
        "req = media.prepare(wav, 'a' * 64, None, 'en', None)\n"
        "assert req.kind == 'speech'\n"
        "assert len(media.payload(wav, req, 1)) > 0\n"
        "res = Speech(\n"
        "    language='en',\n"
        "    segments=[Segment(start=0.0, end=0.2, text='hi', words=[Word(word='hi', start=0.0, end=0.2)])],\n"
        ")\n"
        "assert '[00:00:00] hi' in render.render(req, 1, res, False)\n"
        "assert json.loads(render.render(req, 1, res, True))['text'] == 'hi'\n"
        "incoming = io.BytesIO()\n"
        "send_hello(incoming, Hello(version='0.1.4', cache_root='/c', config_path='/cfg'))\n"
        "send(incoming, json.dumps({'page': 1, 'result': res.model_dump()}).encode())\n"
        "incoming.seek(0)\n"
        "cli.exchange(req, wav, False, incoming, io.BytesIO())\n"
        "forbidden = ('pypdfium2', 'PIL', 'bs4', 'soupsieve', 'markdownify', 'modal')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert loaded == [], loaded\n"
    )
    proc_speech = subprocess.run(
        [sys.executable, "-c", speech_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_speech.returncode == 0, proc_speech.stderr

    image_script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from transcribe import media\n"
        f"photo = Path({str(photo)!r})\n"
        "req = media.prepare(photo, 'b' * 64, None, None, None)\n"
        "assert req.kind == 'image'\n"
        "assert media.payload(photo, req, 1).startswith(b'\\x89PNG')\n"
        "forbidden = ('pypdfium2', 'bs4', 'soupsieve', 'markdownify', 'modal')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert loaded == [], loaded\n"
    )
    proc_image = subprocess.run(
        [sys.executable, "-c", image_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_image.returncode == 0, proc_image.stderr

    pdf_script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from transcribe import media\n"
        f"pdf = Path({str(pdf)!r})\n"
        "req = media.prepare(pdf, 'c' * 64, None, None, None)\n"
        "assert req.kind == 'pdf' and req.pages == (1,)\n"
        "forbidden = ('PIL', 'bs4', 'soupsieve', 'markdownify', 'modal')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert loaded == [], loaded\n"
    )
    proc_pdf = subprocess.run(
        [sys.executable, "-c", pdf_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_pdf.returncode == 0, proc_pdf.stderr


def test_is_image_rejects_corrupt_magic_bytes_and_riff_wave(tmp_path):
    from transcribe.media import is_image

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\nnot-a-valid-png")
    assert is_image(corrupt_png) is False

    riff_wav = tmp_path / "hdr.wav"
    riff_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    assert is_image(riff_wav) is False

    corrupt_webp = tmp_path / "corrupt.webp"
    corrupt_webp.write_bytes(b"RIFF\x24\x00\x00\x00WEBPbad!")
    assert is_image(corrupt_webp) is False
