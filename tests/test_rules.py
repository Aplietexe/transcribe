"""A project rule holds however a path gets to the project. Runs on all three computers."""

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


@pytest.mark.parametrize("seed", range(8))
def test_every_way_to_a_file(seed, tmp_path, monkeypatch):
    """Files, folders and links to them, in projects that link to each other in any way."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    chance = random.Random(seed)
    # Each place with the projects that one gets into on the way.
    folders, files = [], []
    for project in ("Proyecto ñ", "other", "third"):
        folder = tmp_path / project / "deep"
        (folder / "x").mkdir(parents=True)
        (folder / "talk.wav").touch()
        folders.append((folder, {project}))
    for number in range(8):
        place, passed = chance.choice(folders)
        target, further = chance.choice(folders)
        link = place / f"link {number}"
        if chance.random() < 0.6:
            link.symlink_to(target, target_is_directory=True)
            folders.append((link, passed | further))
        else:
            file, further = chance.choice([(target / "talk.wav", further), *files])
            link.symlink_to(file)
            files.append((link, passed | further))
    files += [(folder / "talk.wav", passed) for folder, passed in folders]
    (tmp_path / "way in").symlink_to(tmp_path / "Proyecto ñ", target_is_directory=True)
    (tmp_path / "gone").mkdir()

    roots = [tmp_path / "Proyecto ñ", "~/Proyecto ñ", tmp_path / "way in"]
    roots.append("~/gone/../way in")
    for current, passed in folders:
        root = str(chance.choice(roots))
        rules = [config.Rule(root, []), config.Rule(str(tmp_path / "none"), [])]
        monkeypatch.chdir(current)
        monkeypatch.setenv("PWD", str(current))
        for file, further in files:
            for spelled in spellings(file):
                if "Proyecto ñ" in passed | further:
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
