import os
import re
import sys
import tomllib
import unicodedata
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field

from .model import Distro, Failure, Record, Token, exact_int

_WSL_DRIVE = re.compile(r"^/mnt/[a-zA-Z](?:/|$)")


def canonical(path: Path) -> Path:
    text = unicodedata.normalize("NFC", str(path))
    if sys.platform in ("darwin", "win32") or _WSL_DRIVE.match(text):
        text = text.casefold()
    return Path(text)


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "transcribe/config.toml"


def cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "transcribe"


class Rule(Record):
    path: str
    allow: list[Token]


class Workspace(Record):
    profile: Token
    name: Token
    verified_on: date
    spend_limit: Annotated[Literal[0], BeforeValidator(exact_int)]
    grant: Annotated[Literal[30], BeforeValidator(exact_int)]


class Settings(Record):
    host: Literal["local", "wsl"] = (
        "wsl" if sys.platform in ("win32", "darwin") else "local"
    )
    wsl_distribution: Distro = "Ubuntu"
    rule: list[Rule] = Field(default_factory=list)
    workspace: list[Workspace] = Field(default_factory=list)

    def scope(self, source: Path | None) -> tuple[str, ...] | None:
        paths = [Path.cwd()]
        if source is not None:
            paths.extend((Path(os.path.abspath(source)), source.resolve()))
        candidates = [canonical(path) for path in paths]
        allowed = None
        for rule in self.rule:
            try:
                root = Path(rule.path).expanduser()
                if not root.is_absolute() or "\0" in rule.path:
                    raise Failure("policy paths must be absolute and NUL-free", 77)
                resolved = root.resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                raise Failure("cannot resolve project policy path", 77) from exc
            roots = canonical(root), canonical(resolved)
            if any(path.is_relative_to(base) for path in candidates for base in roots):
                allowed = (
                    set(rule.allow)
                    if allowed is None
                    else allowed.intersection(rule.allow)
                )
        if allowed is None:
            return None
        if not allowed:
            raise Failure("project policy forbids automatic transcription", 77)
        return tuple(sorted(allowed))


def settings() -> Settings:
    path = config_path()
    try:
        with path.open("rb") as f:
            config = Settings.model_validate(tomllib.load(f))
        if len({w.name for w in config.workspace}) != len(config.workspace):
            raise Failure("duplicate workspace name", 77)
        if len({w.profile for w in config.workspace}) != len(config.workspace):
            raise Failure("duplicate workspace profile", 77)
        return config
    except FileNotFoundError as exc:
        if sys.platform in ("win32", "darwin"):
            raise Failure(f"missing remote client policy at {path}", 77) from exc
        return Settings()
    except (OSError, ValueError) as exc:
        raise Failure(f"invalid configuration at {path}", 77) from exc
