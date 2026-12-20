import pytest

from transcribe.config import Rule, Settings, settings
from transcribe.model import Failure


def test_restrict_cwd_and_source(tmp_path, monkeypatch):
    owner = tmp_path / "owner"
    manual = tmp_path / "manual"
    for p in (owner, manual):
        p.mkdir()
    symlink = tmp_path / "alias"
    symlink.symlink_to(manual)
    cfg = Settings(
        rule=[Rule(path=str(owner), allow=["owner"]), Rule(path=str(manual), allow=[])]
    )
    monkeypatch.chdir(owner)
    assert cfg.scope(None) == ("owner",)
    with pytest.raises(Failure):
        cfg.scope(symlink / "book")
    with pytest.raises(Failure):
        cfg.scope(manual / "book")


@pytest.mark.parametrize("text", ["[", "workspaces=[]", "[[workspace]]\nname='p'"])
def test_bad_config_fails_closed(tmp_path, monkeypatch, text):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "transcribe").mkdir()
    (tmp_path / "transcribe/config.toml").write_text(text)
    with pytest.raises(Failure) as failure:
        settings()
    assert failure.value.code == 77


def test_remote_policy_is_required(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(Failure, match="remote client policy"):
        settings()
    cfg = Settings(rule=[Rule(path=str(tmp_path / "School"), allow=[])])
    with pytest.raises(Failure, match="policy"):
        cfg.scope(tmp_path / "SCHOOL" / "book")


def test_drive_mount_rules_are_case_insensitive():
    from pathlib import Path

    cfg = Settings(rule=[Rule(path="/mnt/c/Users/Example/code/ielts", allow=["owner"])])
    assert cfg.scope(Path("/mnt/c/Users/EXAMPLE/Code/IELTS/book.pdf")) == ("owner",)
    assert cfg.scope(Path("/mnt/c/Users/EXAMPLE/Code/IELTS-other/book.pdf")) is None
