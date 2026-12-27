import os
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
    canonical,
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


def test_scope_symlinks_chained_shared_broken_cyclic_and_dotdot(tmp_path, monkeypatch):
    real = tmp_path / "real"
    sub = real / "sub"
    outside = tmp_path / "outside"
    sub.mkdir(parents=True)
    outside.mkdir()
    reg_file = tmp_path / "regular.txt"
    reg_file.write_text("x", encoding="utf-8")

    prev = real
    for i in range(4):
        link = tmp_path / f"chain_{i}"
        link.symlink_to(prev, target_is_directory=True)
        prev = link
    shared = tmp_path / "shared"
    shared.symlink_to(prev, target_is_directory=True)
    rel_link = tmp_path / "rel_sub"
    rel_link.symlink_to(os.path.join("real", "sub"), target_is_directory=True)

    missing_target = tmp_path / "missing_target"
    broken = tmp_path / "broken"
    broken.symlink_to(missing_target, target_is_directory=True)
    broken_chain = tmp_path / "broken_chain"
    broken_chain.symlink_to(broken, target_is_directory=True)

    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b, target_is_directory=True)
    loop_b.symlink_to(loop_a, target_is_directory=True)

    monkeypatch.chdir(outside)

    chained_cfg = Settings(
        rule=[
            Rule(path=str(shared), allow=["a", "b"]),
            Rule(path=str(rel_link), allow=["b", "c"]),
            Rule(path=str(real / "sub" / ".."), allow=["b", "f"]),
            Rule(path=str(real / "missing" / ".." / "sub"), allow=["b", "d"]),
            Rule(path=str(reg_file / "child"), allow=[]),
            Rule(path=str(reg_file / ".." / "real" / "sub"), allow=["b", "e"]),
        ]
    )
    assert Settings().scope(None) is None
    assert Settings().scope(sub / "doc.pdf") is None
    assert chained_cfg.scope(sub / "doc.pdf") == ("b",)
    assert chained_cfg.scope(shared / "sub" / "doc.pdf") == ("b",)
    assert chained_cfg.scope(outside / "doc.pdf") is None

    monkeypatch.chdir(sub)
    assert chained_cfg.scope(None) == ("b",)
    monkeypatch.chdir(outside)

    broken_cfg = Settings(
        rule=[
            Rule(path=str(broken), allow=["a", "b"]),
            Rule(path=str(broken_chain), allow=["b", "c"]),
        ]
    )
    assert broken_cfg.scope(broken / "doc.pdf") == ("b",)
    assert broken_cfg.scope(missing_target / "doc.pdf") == ("b",)
    assert broken_cfg.scope(outside / "doc.pdf") is None

    broken_dotdot_cfg = Settings(
        rule=[Rule(path=str(broken / ".." / "real" / "sub"), allow=["ok"])]
    )
    assert broken_dotdot_cfg.scope(sub / "doc.pdf") == ("ok",)

    cyclic_cfg = Settings(rule=[Rule(path=str(loop_a), allow=["a"])])
    with pytest.raises(RuntimeError):
        cyclic_cfg.scope(outside / "doc.pdf")

    if os.name == "posix":
        loop_parent_cfg = Settings(rule=[Rule(path=f"{loop_a}/..", allow=["up"])])
        assert loop_parent_cfg.scope(sub / "doc.pdf") == ("up",)
        dbl_slash_cfg = Settings(
            rule=[Rule(path="//" + sub.as_posix().lstrip("/"), allow=["dbl"])]
        )
        assert dbl_slash_cfg.scope(sub / "doc.pdf") == ("dbl",)
        norm_cfg = Settings(rule=[Rule(path=f"{real}//./sub/", allow=["norm"])])
        assert norm_cfg.scope(sub / "doc.pdf") == ("norm",)


def test_scope_relative_rule_rejected_even_after_forbidding_rule(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    forbid_then_rel = Settings(
        rule=[
            Rule(path=str(work), allow=[]),
            Rule(path="relative/folder", allow=["owner"]),
        ]
    )
    for src in (None, work / "doc.pdf"):
        with pytest.raises(Failure, match="policy paths must be absolute") as err:
            forbid_then_rel.scope(src)
        assert err.value.code == 77

    disjoint_then_rel = Settings(
        rule=[
            Rule(path=str(tmp_path), allow=["a"]),
            Rule(path=str(work), allow=["b"]),
            Rule(path="relative/other", allow=["c"]),
        ]
    )
    with pytest.raises(Failure, match="policy paths must be absolute") as err:
        disjoint_then_rel.scope(work / "doc.pdf")
    assert err.value.code == 77

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    tilde_cfg = Settings(rule=[Rule(path="~/work", allow=["home"])])
    assert tilde_cfg.scope(None) == ("home",)
    assert tilde_cfg.scope(work / "doc.pdf") == ("home",)


def test_scope_unicode_nfd_nfc_and_wsl_drive_boundaries(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    nfc_dir = tmp_path / unicodedata.normalize("NFC", "Exámenes")
    nfc_dir.mkdir()
    alias = tmp_path / "alias_examenes"
    alias.symlink_to(nfc_dir, target_is_directory=True)
    nfd_dir_str = unicodedata.normalize("NFD", str(nfc_dir))
    nfd_file = Path(unicodedata.normalize("NFD", str(nfc_dir / "doc.pdf")))

    monkeypatch.chdir(outside)
    cfg = Settings(
        rule=[
            Rule(path=nfd_dir_str, allow=["a", "b"]),
            Rule(path=str(alias), allow=["b", "c"]),
        ]
    )
    assert cfg.scope(nfc_dir / "doc.pdf") == ("b",)
    assert cfg.scope(nfd_file) == ("b",)
    assert canonical(Path(nfd_dir_str)) == canonical(nfc_dir)

    monkeypatch.chdir(nfc_dir)
    assert cfg.scope(None) == ("b",)
    monkeypatch.chdir(outside)

    if sys.platform != "win32":
        to_drv = tmp_path / "to_mnt_c"
        to_drv.symlink_to("/mnt/c/Users/MixedCase")
        wsl_cfg = Settings(
            rule=[
                Rule(path="/mnt/C/Users/Example", allow=["drv"]),
                Rule(path="/mnt/cd/CaseSensitive", allow=["cd"]),
                Rule(path="/MNT/c/UpperMnt", allow=["upper"]),
                Rule(path=str(to_drv), allow=["link"]),
            ]
        )
        assert wsl_cfg.scope(Path("/mnt/c/users/EXAMPLE/a.pdf")) == ("drv",)
        assert wsl_cfg.scope(Path("/mnt/cd/CaseSensitive/a.pdf")) == ("cd",)
        assert wsl_cfg.scope(Path("/MNT/c/UpperMnt/a.pdf")) == ("upper",)
        assert wsl_cfg.scope(Path("/mnt/c/users/mixedcase/a.pdf")) == ("link",)
        if sys.platform != "darwin":
            assert wsl_cfg.scope(Path("/mnt/cd/casesensitive/a.pdf")) is None
            assert wsl_cfg.scope(Path("/MNT/c/uppermnt/a.pdf")) is None


def test_scope_memoizes_path_resolution_across_rules(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    real = tmp_path / "real"
    outside.mkdir()
    real.mkdir()
    monkeypatch.chdir(outside)

    if os.name == "posix":
        prev = real
        for i in range(5):
            link = tmp_path / f"sym_{i}"
            link.symlink_to(prev, target_is_directory=True)
            prev = link
        for i in range(5):
            (real / f"d_{i}").mkdir()
        rules = [
            Rule(path=str(tmp_path / "missing_root" / f"m_{i}" / "sub"), allow=["a"])
            for i in range(25)
        ] + [Rule(path=str(prev / f"d_{i % 5}"), allow=["a"]) for i in range(25)]
        cfg = Settings(rule=rules)

        real_lstat = os.lstat
        seen_paths: list[str] = []

        def counting_lstat(path):
            seen_paths.append(os.fspath(path))
            return real_lstat(path)

        monkeypatch.setattr(os, "lstat", counting_lstat)
        assert cfg.scope(outside / "doc.pdf") is None
        assert len(seen_paths) <= 2 * len(tmp_path.parts) + 20
        assert not any("/m_" in p for p in seen_paths)
        assert sum(p.endswith("/sym_0") for p in seen_paths) == 1
    else:
        cfg = Settings(
            rule=[Rule(path=str(real / "same"), allow=["a"]) for _ in range(10)]
            + [Rule(path=str(outside), allow=["b"])]
        )
        orig_resolve = Path.resolve
        calls = 0

        def counting_resolve(self, strict=False):
            nonlocal calls
            calls += 1
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", counting_resolve)
        assert cfg.scope(outside / "doc.pdf") == ("b",)
        # 1 for source.resolve() + 1 for the unique non-matching root (0 for matching root)
        assert calls == 2
