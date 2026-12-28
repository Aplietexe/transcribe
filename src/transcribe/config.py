"""The configuration, and what its project rules say about a file."""

import os
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from . import Failure


@dataclass(frozen=True)
class Rule:
    path: str
    allow: list[str]


@dataclass(frozen=True)
class Workspace:
    profile: str
    name: str


def read() -> tuple[list[Rule], list[Workspace]]:
    path = Path.home() / ".config/transcribe/config.toml"
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        rules = [Rule(**rule) for rule in config.pop("rule", [])]
        workspaces = [
            Workspace(**workspace) for workspace in config.pop("workspace", [])
        ]
    except FileNotFoundError:
        return [], []
    except (TypeError, ValueError) as error:
        raise Failure(f"{path}: {error}") from error
    if config:
        raise Failure(f"{path}: unknown setting {next(iter(config))!r}")
    for rule in rules:
        if not Path(rule.path).expanduser().is_absolute():
            raise Failure(f"{path}: {rule.path!r} is not a whole path")
    return rules, workspaces


def ways(path: Path) -> Iterator[Path]:
    """A path as it is written, and as each link on it leads on."""
    yield path
    for part in (path, *path.parents):
        if part.is_symlink():
            target = os.path.join(os.path.realpath(part.parent), os.readlink(part))
            yield from ways(Path(os.path.normpath(target)) / path.relative_to(part))


def allowed(rules: list[Rule], file: Path | None) -> set[str] | None:
    """The workspaces that the rules leave for a file, or None when no rule applies."""
    # Only the shell knows by which link one got here.
    here = Path(os.environ.get("PWD", os.getcwd()))
    if not here.exists() or not here.samefile("."):
        here = Path.cwd()
    starts = [here]
    if file is not None:
        plain = Path(os.path.abspath(file))
        # After a link, .. can lead somewhere else.
        same = plain.exists() and plain.samefile(file)
        starts.append(plain if same else file.resolve())
    folders = set()
    for start in starts:
        for place in (*ways(start), start.resolve()):
            folders |= {place, *place.parents}
    names = None
    for rule in rules:
        root = Path(rule.path).expanduser()
        # The system says which folder a path means, however it is spelled.
        if root.exists() and any(root.samefile(folder) for folder in folders):
            names = set(rule.allow) if names is None else names & set(rule.allow)
    if names is not None and not names:
        raise Failure("a project rule forbids transcribing this", 77)
    return names
