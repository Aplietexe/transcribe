import sys
import unicodedata
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from pydantic import ValidationError

from transcribe.config import Rule, Settings, cache_root, config_path, settings
from transcribe.model import Failure


def test_restrict_cwd_and_source(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    owner = tmp_path / "owner"
    manual = tmp_path / "manual"
    for p in (owner, manual):
        p.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(owner, target_is_directory=True)
    (tmp_path / "book").touch()
    (owner / "external").symlink_to(tmp_path / "book")
    inbound = tmp_path / "inbound"
    outbound = manual / "outbound"
    inbound.symlink_to(manual, target_is_directory=True)
    outbound.symlink_to(owner, target_is_directory=True)
    cfg = Settings(
        rule=[Rule(path="~/alias", allow=["owner"]), Rule(path=str(manual), allow=[])]
    )
    monkeypatch.chdir(owner)
    assert cfg.scope(None) == ("owner",)
    assert cfg.scope(tmp_path / "book") == ("owner",)
    with pytest.raises(Failure) as err:
        cfg.scope(manual / "book")
    assert err.value.code == 77

    monkeypatch.chdir(tmp_path)
    assert cfg.scope(tmp_path / "book") is None
    assert cfg.scope(owner / "book") == ("owner",)
    assert cfg.scope(alias / "book") == ("owner",)
    assert cfg.scope(Path("alias/external")) == ("owner",)
    for folder in (manual, inbound, outbound):
        with pytest.raises(Failure) as err:
            cfg.scope(folder / "book")
        assert err.value.code == 77


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("relative/folder", "absolute"),
        ("~no-such-transcribe-user/notes", "cannot resolve"),
        ("~/bad\0path", "NUL"),
    ],
)
def test_invalid_rule_path_fails_closed(monkeypatch, path, message):
    # Windows can guess a sibling profile for an unknown user if USERNAME is set.
    monkeypatch.delenv("USERNAME", raising=False)
    cfg = Settings(rule=[Rule(path=path, allow=["owner"])])
    with pytest.raises(Failure, match=message) as err:
        cfg.scope(None)
    assert "policy" in str(err.value)
    assert err.value.code == 77


WORKSPACE = '[[workspace]]\nname="a"\nprofile="p"\nverified_on=2026-12-20\n'


@pytest.mark.parametrize(
    "text",
    [
        "[",
        "workspaces=[]",
        "[[workspace]]\nname='p'",
        WORKSPACE + "spend_limit=1\ngrant=30\n",
        WORKSPACE + "spend_limit=false\ngrant=30\n",
        WORKSPACE + "spend_limit=0.0\ngrant=30\n",
        WORKSPACE + "spend_limit=0\ngrant=30.0\n",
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


def test_workspace_accepts_integer_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "transcribe").mkdir()
    (tmp_path / "transcribe/config.toml").write_text(
        WORKSPACE + "spend_limit=0\ngrant=30\n"
    )
    (workspace,) = settings().workspace
    assert (workspace.spend_limit, workspace.grant) == (0, 30)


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
    c_parent = tmp_path if sys.platform == "win32" else Path("/mnt/c/Users")
    d_parent = tmp_path if sys.platform == "win32" else Path("/mnt/d")
    cfg = Settings(
        rule=[
            Rule(path=str(c_parent / "Example/code/ielts"), allow=["owner"]),
            Rule(path=str(d_parent / "School"), allow=[]),
            Rule(path=str(tmp_path / "Exámenes"), allow=[]),
        ]
    )
    assert cfg.scope(c_parent / "EXAMPLE/Code/IELTS/book.pdf") == ("owner",)
    assert cfg.scope(c_parent / "EXAMPLE/Code/IELTS-other/book.pdf") is None
    with pytest.raises(Failure) as err:
        cfg.scope(d_parent / "school/notes.pdf")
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


def test_rule_intersections(tmp_path, monkeypatch):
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
