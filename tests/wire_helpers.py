from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from transcribe.model import Request


def hello_frame(protocol: int = 1) -> bytes:
    body = json.dumps(
        {
            "kind": "hello",
            "protocol": protocol,
            "version": "0.1.4",
            "cache_root": "/c",
            "config_path": "/cfg",
        }
    ).encode()
    return b"TR01" + len(body).to_bytes(4, "big") + body


def write_workspace_config(
    config_root: Path,
    *,
    workspaces: Sequence[tuple[str, str]] = (("primary", "owner"),),
    verified_on: str | None = None,
    rules: str = "",
) -> Path:
    day = verified_on or str(datetime.now(UTC).date())
    folder = config_root / "transcribe"
    folder.mkdir(parents=True, exist_ok=True)
    blocks = [
        f'[[workspace]]\nprofile = "{profile}"\nname = "{name}"\n'
        f"verified_on = {day}\ngrant = 30\nspend_limit = 0\n"
        for profile, name in workspaces
    ]
    # On a Mac the default host is the real helper on WSL.
    text = 'host = "local"\n' + "\n".join(blocks)
    if rules:
        text = f"{text}\n{rules}"
    cfg = folder / "config.toml"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def seed_raw_cache(root: Path, req: Request, page: int, result: dict[str, Any]) -> None:
    key = req.key(page)
    shard = root / key[:2]
    shard.mkdir(parents=True, exist_ok=True)
    path = shard / f"{key}.json"
    path.write_text(json.dumps({"key": key, "result": result}), encoding="utf-8")


@contextmanager
def host_wire_session(
    cmd: Sequence[str | os.PathLike[str]],
    env: Mapping[str, str],
    *,
    umask: int = -1,
    timeout: float = 30,
) -> Generator[tuple[IO[bytes], IO[bytes]]]:
    with subprocess.Popen(
        cmd,
        bufsize=0,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        umask=umask,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            yield proc.stdin, proc.stdout
            out, err = proc.communicate(timeout=timeout)
            assert proc.returncode == 0, err
            assert out == b""
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
