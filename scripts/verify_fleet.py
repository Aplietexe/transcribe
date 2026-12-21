"""Opt-in cross-machine fleet verification for wsl, pc, and mac ($0 Modal credits).

Checks installed `transcribe --version` parity, `transcribe-host` hello-frame
`version` and `cache_root` agreement over real `ssh`/`wsl.exe`, fast exit-77
policy refusal without hitting Modal, and an end-to-end >160 KiB `Done` frame
returned through the real `transcribe` CLI on `wsl`, `pc`, and `mac` (using an
ephemeral random-nonce cache entry cleaned up in `finally`). Never skips an
offline host.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

from transcribe.model import Request
from transcribe.wire import receive, receive_hello, send


def _run(cmd: list[str], *, input_bytes: bytes | None = None, timeout: int = 45):
    return subprocess.run(
        cmd,
        input=input_bytes,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _check_host_hello(label: str, cmd: list[str]) -> tuple[str, str]:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    try:
        try:
            hello = receive_hello(proc.stdout)
        except Exception as exc:
            err = proc.stderr.read().decode(errors="replace").strip()
            raise RuntimeError(
                f"{label} handshake failed: {exc} (stderr={err!r})"
            ) from exc
        req = Request(
            protocol=1,
            digest=hashlib.sha256(b"fleet-probe").hexdigest(),
            kind="image",
            pages=(1,),
            scope=("__fleet_nonexistent_workspace__",),
        )
        send(proc.stdin, req.model_dump_json().encode())
        reply = json.loads(receive(proc.stdout))
        assert reply.get("code") == 77, (
            f"{label}: expected exit-77 error frame, got {reply}"
        )
        send(proc.stdin, b"")
        proc.stdin.close()
        proc.wait(timeout=15)
        return hello.version, hello.cache_root
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _check_pc_hello() -> tuple[str, str]:
    """Run the handshake + exit-77 check directly from Windows to wsl.exe (bypassing Windows sshd binary pipes)."""
    probe = (
        "import hashlib, json, subprocess; "
        "from transcribe.config import settings; "
        "from transcribe.cli import helper_command; "
        "from transcribe.model import Request; "
        "from transcribe.wire import receive, receive_hello, send; "
        "cmd = helper_command(settings()); "
        "p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE); "
        "h = receive_hello(p.stdout); "
        "req = Request(protocol=1, digest=hashlib.sha256(b'fleet-probe').hexdigest(), kind='image', pages=(1,), scope=('__fleet_nonexistent_workspace__',)); "
        "send(p.stdin, req.model_dump_json().encode()); "
        "reply = json.loads(receive(p.stdout)); "
        "assert reply.get('code') == 77, reply; "
        "send(p.stdin, b''); p.stdin.close(); p.wait(timeout=15); "
        "print(json.dumps({'version': h.version, 'cache_root': h.cache_root}))"
    )
    b64 = base64.b64encode(probe.encode("utf-8")).decode("ascii")
    ps = (
        '$py = Join-Path (uv tool dir) "transcribe-filter\\Scripts\\python.exe"; '
        f'& $py -c "import base64; exec(base64.b64decode({b64!r}).decode())"'
    )
    res = _run(["ssh", "pc", ps])
    assert res.returncode == 0, (
        f"pc->wsl handshake failed ({res.returncode}): {res.stderr.decode(errors='replace')}"
    )
    data = json.loads(res.stdout.decode("utf-8").strip().splitlines()[-1])
    return str(data["version"]), str(data["cache_root"])


def _check_large_frame_cli(hosts: list[str], cache_root: Path) -> dict[str, int]:
    """Verify >160 KiB binary frame transfer end-to-end through real transcribe CLIs."""
    nonce = os.urandom(16).hex()
    large_text = f"fleet-ok-{nonce} " + ("x" * (170 * 1024))
    with tempfile.TemporaryDirectory(prefix="transcribe-fleet-") as td:
        img = Path(td) / "probe.png"
        Image.new("RGB", (16, 16), "white").save(img, format="PNG")
        raw = img.read_bytes() + nonce.encode()
        # Append trailing comment chunk? Keep valid PNG by embedding nonce in tEXt via PIL PngInfo
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("fleet", nonce)
        Image.new("RGB", (16, 16), "white").save(img, format="PNG", pnginfo=info)
        raw = img.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        req = Request(protocol=1, digest=digest, kind="image", pages=(1,))
        key = req.key(1)
        entry_path = cache_root / key[:2] / f"{key}.json"
        entry_path.parent.mkdir(parents=True, exist_ok=True)
        entry_path.write_text(
            json.dumps(
                {
                    "key": key,
                    "result": {
                        "html": f"<div data-label='Text'><p>{large_text}</p></div>",
                        "width": 16,
                        "height": 16,
                        "warnings": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        sizes: dict[str, int] = {}
        try:
            for host in hosts:
                if host == "wsl":
                    proc = _run(["transcribe", "--jsonl", "-"], input_bytes=raw)
                elif host == "pc":
                    win_tmp = (
                        Path("/mnt/c/Users/pietr/AppData/Local/Temp")
                        / f"fleet-{nonce}.png"
                    )
                    win_tmp.write_bytes(raw)
                    try:
                        proc = _run(
                            [
                                "ssh",
                                "pc",
                                f"transcribe --jsonl C:\\Users\\pietr\\AppData\\Local\\Temp\\fleet-{nonce}.png",
                            ]
                        )
                    finally:
                        win_tmp.unlink(missing_ok=True)
                else:
                    proc = _run(
                        ["ssh", "mac", "~/.local/bin/transcribe --jsonl -"],
                        input_bytes=raw,
                    )
                assert proc.returncode == 0, (
                    f"{host} CLI large-frame check failed ({proc.returncode}): "
                    f"{proc.stderr.decode(errors='replace')}"
                )
                rec = json.loads(proc.stdout.decode("utf-8"))
                assert f"fleet-ok-{nonce}" in rec["text"]
                assert len(rec["text"]) > 160 * 1024
                sizes[host] = len(proc.stdout)
        finally:
            entry_path.unlink(missing_ok=True)
        return sizes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify transcribe fleet parity ($0)")
    parser.add_argument(
        "--hosts",
        nargs="+",
        default=["wsl", "pc", "mac"],
        choices=["wsl", "pc", "mac"],
    )
    parser.add_argument("--wheel", type=Path, default=None)
    args = parser.parse_args(argv)

    versions: dict[str, str] = {}
    hello_versions: dict[str, str] = {}
    cache_roots: dict[str, str] = {}

    for host in args.hosts:
        if host == "wsl":
            ver = _run(["transcribe", "--version"])
            assert ver.returncode == 0, f"wsl version failed: {ver.stderr.decode()}"
            versions[host] = ver.stdout.decode().strip()
            hv, cr = _check_host_hello("wsl", ["transcribe-host"])
            hello_versions[host], cache_roots[host] = hv, cr
        elif host == "pc":
            ver = _run(["ssh", "pc", "transcribe --version"])
            assert ver.returncode == 0, (
                f"pc unreachable or missing transcribe: {ver.stderr.decode()}"
            )
            versions[host] = ver.stdout.decode().strip()
            hv, cr = _check_pc_hello()
            hello_versions[host], cache_roots[host] = hv, cr
        elif host == "mac":
            ver = _run(["ssh", "mac", "~/.local/bin/transcribe --version"])
            assert ver.returncode == 0, (
                f"mac unreachable or missing transcribe: {ver.stderr.decode()}"
            )
            versions[host] = ver.stdout.decode().strip()
            hv, cr = _check_host_hello(
                "mac->wsl",
                [
                    "ssh",
                    "mac",
                    "ssh -T -o BatchMode=yes wsl '~/.local/bin/transcribe-host'",
                ],
            )
            hello_versions[host], cache_roots[host] = hv, cr

    assert len(set(versions.values())) == 1, f"version skew: {versions}"
    assert len(set(hello_versions.values())) == 1, (
        f"hello version skew: {hello_versions}"
    )
    assert len(set(cache_roots.values())) == 1, f"cache root skew: {cache_roots}"

    shared_root = Path(next(iter(cache_roots.values())))
    sizes = _check_large_frame_cli(args.hosts, shared_root)

    print("Versions:", json.dumps(versions, indent=2))
    print("Hello versions:", json.dumps(hello_versions, indent=2))
    print("Cache roots:", json.dumps(cache_roots, indent=2))
    print("Large-frame CLI bytes:", json.dumps(sizes, indent=2))
    if args.wheel:
        digest = hashlib.sha256(args.wheel.read_bytes()).hexdigest()
        print(f"Reference wheel SHA-256: {digest}")
    print("Fleet parity verification passed ($0 spent).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
