from transcribe.model import Request


def test_page_identity():
    r = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2))
    assert r.key(2) == r.model_copy(update={"pages": (2, 3)}).key(2)
    assert r.key(1) != r.key(2)
    assert r.key(2) != r.model_copy(update={"scope": ("school",)}).key(2)
