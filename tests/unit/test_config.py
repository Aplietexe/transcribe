import sys
import unicodedata
from datetime import date
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from pydantic import ValidationError

from transcribe.config import (
    Rule,
    Settings,
    Workspace,
    cache_root,
    config_path,
    settings,
)
from transcribe.model import Failure


def test_restrict_cwd_and_source(tmp_path, monkeypatch):
    owner = tmp_path / "owner"
    manual = tmp_path / "manual"
    for p in (owner, manual):
        p.mkdir()
    symlink = tmp_path / "alias"
    symlink.symlink_to(manual, target_is_directory=True)
    cfg = Settings(
        rule=[Rule(path=str(owner), allow=["owner"]), Rule(path=str(manual), allow=[])]
    )
    monkeypatch.chdir(owner)
    assert cfg.scope(None) == ("owner",)
    with pytest.raises(Failure):
        cfg.scope(symlink / "book")
    with pytest.raises(Failure):
        cfg.scope(manual / "book")


@pytest.mark.parametrize(
    "text",
    [
        "[",
        "workspaces=[]",
        "[[workspace]]\nname='p'",
        '[[workspace]]\nname="a"\nprofile="p"\nverified_on=2026-12-20\nspend_limit=1\ngrant=30\n',
        '[[workspace]]\nname="a"\nprofile="p"\nverified_on=2026-12-20\nspend_limit=false\ngrant=30\n',
        '[[workspace]]\nname="a"\nprofile="p"\nverified_on=2026-12-20\nspend_limit=0.0\ngrant=30\n',
        '[[workspace]]\nname="a"\nprofile="p"\nverified_on=2026-12-20\nspend_limit=0\ngrant=30.0\n',
        (
            '[[workspace]]\nname="a"\nprofile="p1"\nverified_on=2026-12-20\nspend_limit=0\ngrant=30\n'
            '[[workspace]]\nname="a"\nprofile="p2"\nverified_on=2026-12-20\nspend_limit=0\ngrant=30\n'
        ),
        (
            '[[workspace]]\nname="a"\nprofile="p"\nverified_on=2026-12-20\nspend_limit=0\ngrant=30\n'
            '[[workspace]]\nname="b"\nprofile="p"\nverified_on=2026-12-20\nspend_limit=0\ngrant=30\n'
        ),
    ],
)
def test_bad_config_fails_closed(tmp_path, monkeypatch, text):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "transcribe").mkdir()
    (tmp_path / "transcribe/config.toml").write_text(text)
    with pytest.raises(Failure) as failure:
        settings()
    assert failure.value.code == 77


def test_workspace_rejects_bool_and_float_literals():
    for bad in (False, 0.0):
        with pytest.raises(ValidationError):
            Workspace.model_validate(
                {
                    "profile": "p",
                    "name": "n",
                    "verified_on": date(2026, 12, 20),
                    "spend_limit": bad,
                    "grant": 30,
                }
            )


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_remote_policy_is_required(tmp_path, monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(Failure, match="remote client policy") as err:
        settings()
    assert err.value.code == 77
    cfg = Settings(rule=[Rule(path=str(tmp_path / "School"), allow=[])])
    with pytest.raises(Failure, match="policy"):
        cfg.scope(tmp_path / "SCHOOL" / "book")


def test_drive_mount_rules_and_nfd_paths_on_linux(tmp_path):
    if sys.platform == "win32":
        ielts = str(tmp_path / "code" / "ielts")
        school = str(tmp_path / "School")
        cfg = Settings(
            rule=[
                Rule(path=ielts, allow=["owner"]),
                Rule(path=school, allow=[]),
                Rule(path=str(tmp_path / "Exámenes"), allow=[]),
            ]
        )
        assert cfg.scope(tmp_path / "CODE" / "IELTS" / "book.pdf") == ("owner",)
        assert cfg.scope(tmp_path / "CODE" / "IELTS-other" / "book.pdf") is None
        with pytest.raises(Failure) as err:
            cfg.scope(tmp_path / "school" / "notes.pdf")
        assert err.value.code == 77
    else:
        cfg = Settings(
            rule=[
                Rule(path="/mnt/c/Users/Example/code/ielts", allow=["owner"]),
                Rule(path="/mnt/d/School", allow=[]),
                Rule(path=str(tmp_path / "Exámenes"), allow=[]),
            ]
        )
        assert cfg.scope(Path("/mnt/c/Users/EXAMPLE/Code/IELTS/book.pdf")) == ("owner",)
        assert cfg.scope(Path("/mnt/c/Users/EXAMPLE/Code/IELTS-other/book.pdf")) is None
        with pytest.raises(Failure) as err:
            cfg.scope(Path("/mnt/d/school/notes.pdf"))
        assert err.value.code == 77
    nfd_source = Path(unicodedata.normalize("NFD", str(tmp_path / "Exámenes/a.pdf")))
    with pytest.raises(Failure) as err:
        cfg.scope(nfd_source)
    assert err.value.code == 77


def test_empty_xdg_env_vars_fall_back_to_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    work = tmp_path / "cwd"
    (home / ".config/transcribe").mkdir(parents=True)
    work.mkdir()
    (home / ".config/transcribe/config.toml").write_text(
        f"[[rule]]\npath = '{work}'\nallow = []\n", encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    monkeypatch.chdir(work)
    assert config_path() == home / ".config/transcribe/config.toml"
    assert cache_root() == home / ".cache/transcribe"
    with pytest.raises(Failure) as err:
        settings().scope(None)
    assert err.value.code == 77


def test_wsl_distribution_accepts_dotted_names_and_rejects_bad_prefixes():
    assert Settings(wsl_distribution="Ubuntu-24.04").wsl_distribution == "Ubuntu-24.04"
    for bad in ("-bad", ".hidden", "has space", "a/b"):
        with pytest.raises(ValidationError):
            Settings(wsl_distribution=bad)


def test_relative_rule_path_and_rule_intersections(tmp_path, monkeypatch):
    bad_cfg = Settings(rule=[Rule(path="relative/folder", allow=["owner"])])
    with pytest.raises(Failure) as err:
        bad_cfg.scope(None)
    assert err.value.code == 77

    folder = tmp_path / "course"
    folder.mkdir()
    monkeypatch.chdir(folder)
    inter = Settings(
        rule=[
            Rule(path=str(tmp_path), allow=["a", "b"]),
            Rule(path=str(folder), allow=["b", "c"]),
        ]
    )
    assert inter.scope(folder / "notes.pdf") == ("b",)

    disjoint = Settings(
        rule=[
            Rule(path=str(tmp_path), allow=["a"]),
            Rule(path=str(folder), allow=["b"]),
        ]
    )
    with pytest.raises(Failure) as err:
        disjoint.scope(folder / "notes.pdf")
    assert err.value.code == 77


@hsettings(deadline=None)
@given(
    st.lists(
        st.lists(st.sampled_from(["w1", "w2", "w3"]), unique=True),
        min_size=1,
        max_size=5,
    )
)
def test_adding_rules_never_widens_scope(allowlists):
    base = Path.home() / "transcribe-prop-root"
    rules = [Rule(path=str(base), allow=a) for a in allowlists]
    expected = set(allowlists[0])
    for a in allowlists[1:]:
        expected &= set(a)
    cfg = Settings(rule=rules)
    if not expected:
        with pytest.raises(Failure) as err:
            cfg.scope(base / "f.pdf")
        assert err.value.code == 77
    else:
        assert cfg.scope(base / "f.pdf") == tuple(sorted(expected))
