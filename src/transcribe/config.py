"""The configuration, and what its project rules say about a file."""

import os
import tomllib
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


def allowed(rules: list[Rule], file: Path | None) -> set[str] | None:
    """The workspaces that the rules leave for a file, or None when no rule applies."""
    places = [Path.cwd()]
    if file is not None:
        places += [Path(os.path.abspath(file)), file.resolve()]
    folders = {folder for place in places for folder in (place, *place.parents)}
    names = None
    for rule in rules:
        root = Path(rule.path).expanduser()
        # The system says which folder a path means, however it is spelled.
        if root.exists() and any(root.samefile(folder) for folder in folders):
            names = set(rule.allow) if names is None else names & set(rule.allow)
    if names is not None and not names:
        raise Failure("a project rule forbids transcribing this", 77)
    return names
