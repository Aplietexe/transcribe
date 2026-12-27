"""A project rule holds however a path gets to the project. Runs on all three computers."""

import itertools
import os
import random
import sys
from pathlib import Path

import pytest

from transcribe import Failure, config


def spellings(path: Path) -> list[str]:
    """Other ways to write the same path."""
    ways = [str(path), str(path.parent / "x" / ".." / path.name), os.path.relpath(path)]
    if sys.platform != "linux":
        ways.append(str(path).upper())
    return ways


def test_every_way_to_a_file(tmp_path, monkeypatch):
    """The file, a link to it, and the current folder, each inside or outside of a project."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    inside, outside = tmp_path / "Proyecto ñ/deep", tmp_path / "other/deep"
    for folder in (inside, outside):
        (folder / "x").mkdir(parents=True)
        (folder / "talk.wav").touch()
    linked = []
    for place, target in itertools.product((inside, outside), repeat=2):
        name = f"link-to-{target.parent.name}"
        (place / f"{name}.wav").symlink_to(target / "talk.wav")
        (place / name).symlink_to(target, target_is_directory=True)
        held = inside in (place, target)
        linked += [(place / f"{name}.wav", held), (place / name / "talk.wav", held)]
    (tmp_path / "way in").symlink_to(inside.parent, target_is_directory=True)
    files = [(inside / "talk.wav", True), (outside / "talk.wav", False), *linked]

    for root in (
        inside.parent,
        "~/Proyecto ñ",
        tmp_path / "way in",
        "~/gone/../way in",
    ):
        if root == "~/gone/../way in":
            (tmp_path / "gone").mkdir()
        rules = [config.Rule(str(root), []), config.Rule(str(tmp_path / "none"), [])]
        for current in (inside, outside):
            monkeypatch.chdir(current)
            for file, held in files:
                for spelled in spellings(file):
                    if held or current == inside:
                        with pytest.raises(Failure) as refusal:
                            config.allowed(rules, Path(spelled))
                        assert refusal.value.code == 77
                    else:
                        assert config.allowed(rules, Path(spelled)) is None


def test_rules_within_rules(tmp_path, monkeypatch):
    """Where several rules hold, only what all of them allow is left."""
    monkeypatch.chdir(tmp_path)
    chance = random.Random(1)
    folders = [tmp_path / "/".join("abcdef"[:depth]) for depth in range(1, 7)]
    folders[-1].mkdir(parents=True)
    file = folders[-1] / "book.pdf"
    file.touch()
    for _ in range(300):
        rules, left = [], None
        for folder in folders:
            if chance.random() < 0.4:
                names = chance.sample(["one", "two", "three"], chance.randint(1, 3))
                rules.append(config.Rule(str(folder), names))
                left = {n for n in names if left is None or n in left}
        chance.shuffle(rules)
        if left == set():
            with pytest.raises(Failure):
                config.allowed(rules, file)
        else:
            assert config.allowed(rules, file) == left


@pytest.mark.parametrize(
    "text",
    [
        '[[rules]]\npath = "/a"\nallow = []',
        '[[rule]]\npath = "/a"\nalow = []',
        '[[rule]]\npath = "projects/a"\nallow = []',
        '[[rule]]\npath = "/a"',
        "[[rule",
        'host = "wsl"',
    ],
)
def test_mistakes_in_the_configuration(text, tmp_path, monkeypatch):
    """A rule with a slip of the pen must not be a rule that never holds."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    file = tmp_path / ".config/transcribe/config.toml"
    file.parent.mkdir(parents=True)
    file.write_text(text)
    with pytest.raises(Failure) as mistake:
        config.read()
    assert str(file) in str(mistake.value)
