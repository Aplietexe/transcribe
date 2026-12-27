import os
import re
import stat
import sys
import tomllib
import unicodedata
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field

from .model import Distro, Failure, Record, Token, exact_int

_WSL_DRIVE = re.compile(r"^/mnt/[a-zA-Z](?:/|$)")


def _canonical_str(path: Path | str, *, casefold: bool | None = None) -> str:
    if isinstance(path, str) and path.isascii():
        text = path
    else:
        text = unicodedata.normalize("NFC", str(path))
    if casefold is None:
        casefold = sys.platform in ("darwin", "win32")
    if casefold or (text.startswith("/mnt/") and _WSL_DRIVE.match(text)):
        text = text.casefold()
    return text


def canonical(path: Path) -> Path:
    return Path(_canonical_str(path))


def _posix_root(raw: str) -> str:
    if raw.startswith("/"):
        if (
            "//" not in raw
            and "/./" not in raw
            and not raw.endswith("/.")
            and (len(raw) == 1 or not raw.endswith("/"))
        ):
            return raw
        return str(Path(raw))
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise Failure("policy paths must be absolute", 77)
    return str(root)


class _PosixResolver:
    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: dict[str, bool | tuple[str, int]] = {"/": True}

    def resolve(self, raw: str) -> str:
        if "\x00" in raw:
            return str(Path(raw).resolve())
        path, _, ok = self._walk("/", 0, raw, set())
        return path if ok else str(Path(raw).resolve())

    def _walk(
        self,
        path: str,
        missing_depth: int,
        rest: str,
        resolving: set[str],
    ) -> tuple[str, int, bool]:
        if rest.startswith("/"):
            path = "/"
            missing_depth = 0
        entries = self._entries
        for name in rest.split("/"):
            if not name or name == ".":
                continue
            if name == "..":
                if path != "/":
                    path = path.rsplit("/", 1)[0] or "/"
                    if missing_depth:
                        missing_depth -= 1
                continue
            if missing_depth:
                path = f"{path}/{name}"
                missing_depth += 1
                continue
            newpath = f"/{name}" if path == "/" else f"{path}/{name}"
            entry = entries.get(newpath)
            if entry is None:
                if newpath in resolving:
                    return "", 0, False
                try:
                    mode = os.lstat(newpath).st_mode
                except OSError:
                    entry = False
                else:
                    if stat.S_ISDIR(mode):
                        entry = True
                    elif stat.S_ISLNK(mode):
                        resolving.add(newpath)
                        try:
                            target = os.readlink(newpath)
                            res_path, res_missing, ok = self._walk(
                                path, 0, target, resolving
                            )
                        finally:
                            resolving.remove(newpath)
                        if not ok:
                            return "", 0, False
                        entry = (res_path, res_missing)
                    else:
                        entry = False
                entries[newpath] = entry
            if entry is True:
                path = newpath
            elif entry is False:
                path = newpath
                missing_depth = 1
            else:
                path, missing_depth = entry
        return path, missing_depth, True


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
        if not self.rule:
            return None
        casefold = sys.platform in ("darwin", "win32")
        ancestors: set[str] = set()
        for p in paths:
            cp = Path(_canonical_str(p, casefold=casefold))
            ancestors.add(str(cp))
            for parent in cp.parents:
                ancestors.add(str(parent))
        resolver = _PosixResolver() if os.name == "posix" else None
        resolved_cache: dict[str, str] = {}
        allowed = None
        for rule in self.rule:
            if resolver is not None:
                root_str = _posix_root(rule.path)
                matched = _canonical_str(root_str, casefold=casefold) in ancestors
                if not matched:
                    resolved_str = resolver.resolve(root_str)
                    if resolved_str != root_str:
                        matched = (
                            _canonical_str(resolved_str, casefold=casefold) in ancestors
                        )
            else:
                root = Path(rule.path).expanduser()
                if not root.is_absolute():
                    raise Failure("policy paths must be absolute", 77)
                root_str = str(root)
                matched = _canonical_str(root_str, casefold=casefold) in ancestors
                if not matched:
                    resolved_canon = resolved_cache.get(root_str)
                    if resolved_canon is None:
                        resolved_canon = _canonical_str(
                            str(root.resolve()), casefold=casefold
                        )
                        resolved_cache[root_str] = resolved_canon
                    matched = resolved_canon in ancestors
            if matched:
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
        for field in ("name", "profile"):
            if len({getattr(w, field) for w in config.workspace}) != len(
                config.workspace
            ):
                raise Failure(f"duplicate workspace {field}", 77)
        return config
    except FileNotFoundError as exc:
        if sys.platform in ("win32", "darwin"):
            raise Failure(f"missing remote client policy at {path}", 77) from exc
        return Settings()
    except (OSError, ValueError) as exc:
        raise Failure(f"invalid configuration at {path}", 77) from exc
