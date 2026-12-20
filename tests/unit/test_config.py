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
