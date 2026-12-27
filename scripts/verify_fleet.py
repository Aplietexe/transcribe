"""Opt-in fleet check for wsl, pc, and mac.

Only a project refusal request reaches the installed helper. Each installed
client reads a synthetic >160 KiB Done frame from WSL and renders JSONL.
Versions must agree within each role. The optional wheel digest identifies
the reference file only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
import secrets
import shlex
import subprocess
import tempfile
from pathlib import Path

from transcribe.model import Layout
from transcribe.wire import Done, Hello, send, send_hello


def _probe(frame: str) -> None:
    """Run inside each uv tool environment, including Windows before wsl.exe."""
    import io
    import os
    import shlex
    import subprocess
    import sys
    from pathlib import Path

    from transcribe import package_version
    from transcribe.cli import exchange, helper_command
    from transcribe.config import settings
    from transcribe.media import Media
    from transcribe.model import Request
    from transcribe.wire import Error, receive, receive_hello, send

    cli = (
        Path.home() / ".local/bin/transcribe"
        if sys.platform == "darwin"
        else "transcribe"
    )
    version = subprocess.check_output([cli, "--version"], text=True, timeout=10).strip()
    if version != f"transcribe {package_version()}":
        raise RuntimeError(
            f"CLI and uv tool versions disagree: {version!r}, {package_version()}"
        )
    print(version, flush=True)

    cfg = settings()
    command = helper_command(cfg)
    request = Request(protocol=1, digest="0" * 64, kind="image", pages=(1,), scope=())
    packet = io.BytesIO()
    send(packet, request.model_dump_json(exclude_none=True).encode())
    host = subprocess.run(
        command,
        input=packet.getvalue(),
        stdout=subprocess.PIPE,
        timeout=15,
        check=False,
    )
    stream = io.BytesIO(host.stdout)
    hello = receive_hello(stream)
    host.check_returncode()
    reply = Error.model_validate_json(receive(stream))
    if reply.code != 77:
        raise RuntimeError(f"expected exit-77 error frame, got {reply}")
    sys.stdout.buffer.write(hello.model_dump_json().encode() + b"\n")

    replay = ["/bin/cat", frame]
    if cfg.host == "wsl":
        # wsl.exe passes argv directly. SSH takes one remote shell command.
        remote = replay if sys.platform == "win32" else [shlex.join(replay)]
        replay = [*command[:-1], *remote]
    data = subprocess.check_output(replay, stdin=subprocess.DEVNULL, timeout=15)
    exchange(Media(request, Path(os.devnull)), True, io.BytesIO(data), io.BytesIO())


def _client_command(host: str, frame: Path) -> list[str]:
    source = f"{inspect.getsource(_probe)}\n_probe({str(frame)!r})"
    encoded = base64.b64encode(source.encode()).decode()
    run = f"import base64; exec(base64.b64decode('{encoded}'))"
    if host == "pc":
        return [
            "ssh",
            "pc",
            (
                '$py = Join-Path (uv tool dir) "transcribe-filter\\Scripts\\python.exe"; '
                f'& $py -I -c "{run}"; exit $LASTEXITCODE'
            ),
        ]
    if host == "mac":
        command = (
            'PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"; '
            "tools=$(uv tool dir) && "
            f'"$tools/transcribe-filter/bin/python" -I -c {shlex.quote(run)}'
        )
        return ["ssh", "mac", command]
    tools = subprocess.check_output(["uv", "tool", "dir"], text=True, timeout=15)
    return [str(Path(tools.strip()) / "transcribe-filter/bin/python"), "-I", "-c", run]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify client and helper parity separately without submitting work."
    )
    parser.add_argument(
        "--hosts",
        nargs="+",
        default=["wsl", "pc", "mac"],
        choices=["wsl", "pc", "mac"],
    )
    parser.add_argument("--wheel", type=Path, help="Hash a reference file only.")
    args = parser.parse_args(argv)

    versions: dict[str, str] = {}
    hello_versions: dict[str, str] = {}
    cache_roots: dict[str, str] = {}
    sizes: dict[str, int] = {}

    text = f"fleet-ok-{secrets.token_hex(16)} " + "x" * (170 * 1024)
    result = Layout(html=f"<p>{text}</p>", width=16, height=16)
    with tempfile.TemporaryDirectory(prefix="fleet-", dir="/tmp") as folder:
        frame = Path(folder) / "reply"
        with frame.open("wb") as stream:
            send_hello(stream, Hello(version="fixture", cache_root="", config_path=""))
            send(stream, Done(page=1, result=result).model_dump_json().encode())
        for host in args.hosts:
            proc = subprocess.run(
                _client_command(host, frame),
                capture_output=True,
                timeout=45,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError(
                    f"{host} probe failed ({proc.returncode}): "
                    f"{proc.stderr.decode(errors='replace')}"
                )
            version, header, output = proc.stdout.split(b"\n", 2)
            versions[host] = version.decode().strip()
            hello = Hello.model_validate_json(header)
            hello_versions[host] = hello.version
            cache_roots[host] = hello.cache_root
            if json.loads(output)["text"] != text:
                raise RuntimeError(f"{host} large-frame output mismatch")
            sizes[host] = len(output)

    if len(set(versions.values())) != 1:
        raise RuntimeError(f"client version skew: {versions}")
    if len(set(hello_versions.values())) != 1:
        raise RuntimeError(f"helper version skew: {hello_versions}")
    if len(set(cache_roots.values())) != 1:
        raise RuntimeError(f"cache root skew: {cache_roots}")

    print("Versions:", json.dumps(versions, indent=2))
    print("Hello versions:", json.dumps(hello_versions, indent=2))
    print("Cache roots:", json.dumps(cache_roots, indent=2))
    print("Large-frame CLI bytes:", json.dumps(sizes, indent=2))
    if args.wheel:
        digest = hashlib.sha256(args.wheel.read_bytes()).hexdigest()
        print(f"Reference wheel SHA-256: {digest} (installed files were not compared)")
    print("Fleet parity passed within each role. No transcription was submitted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
