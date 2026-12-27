"""Shared stdlib + transcribe.model test helpers (no modal or fcntl imports)."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from transcribe.model import Request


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
    text = "\n".join(blocks)
    if rules:
        text = f"{text}\n{rules}"
    cfg = folder / "config.toml"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def seed_raw_cache(root: Path, req: Request, page: int, result: dict[str, Any]) -> Path:
    key = req.key(page)
    shard = root / key[:2]
    shard.mkdir(parents=True, exist_ok=True)
    path = shard / f"{key}.json"
    path.write_text(json.dumps({"key": key, "result": result}), encoding="utf-8")
    return path


@contextmanager
def host_wire_session(
    cmd: Sequence[str | os.PathLike[str]],
    env: Mapping[str, str],
    *,
    umask: int | None = None,
    timeout: float = 30,
) -> Generator[tuple[IO[bytes], IO[bytes]]]:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        umask=-1 if umask is None else umask,
    )
    assert (
        proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    )
    try:
        yield proc.stdin, proc.stdout
        proc.stdin.close()
        rc = proc.wait(timeout=timeout)
        err = proc.stderr.read()
        assert rc == 0, err
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            with suppress(OSError):
                stream.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
