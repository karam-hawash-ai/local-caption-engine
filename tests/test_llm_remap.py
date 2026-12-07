from caption_engine.core.llm_polish import _is_degenerate, remap_words
from caption_engine.core.models import Word


def _w(spec):
    return [Word(t, s, e) for t, s, e in spec]


def test_one_to_one_casing_keeps_timestamps():
    out = remap_words(_w([("api", 0.0, 1.0), ("server", 1.0, 2.0)]), "API server")
    assert [w.text for w in out] == ["API", "server"]
    assert out[0].start == 0.0 and out[0].end == 1.0
    assert out[1].start == 1.0 and out[1].end == 2.0


def test_many_to_one_n8n():
    out = remap_words(_w([("N", 0.0, 0.5), ("10", 0.5, 1.0), ("N", 1.0, 1.5)]), "n8n")
    assert [w.text for w in out] == ["n8n"]
    assert out[0].start == 0.0 and abs(out[0].end - 1.5) < 1e-9


def test_deletion_drops_word():
    out = remap_words(_w([("um", 0.0, 0.5), ("hello", 0.5, 1.0)]), "hello")
    assert [w.text for w in out] == ["hello"]
    assert out[0].start == 0.5


def test_insertion_anchors_to_neighbor():
    out = remap_words(_w([("lets", 0.0, 0.5), ("go", 0.5, 1.0)]), "let's really go")
    assert [w.text for w in out] == ["let's", "really", "go"]
    # inserted word sits at the boundary, never produces a negative duration
    for w in out:
        assert w.end >= w.start


def test_degenerate_detection():
    assert _is_degenerate("", "hello")
    assert _is_degenerate("x" * 50, "hi")
    assert not _is_degenerate("Hi there", "hi there")


def test_empty_correction_returns_nothing():
    assert remap_words(_w([("a", 0.0, 1.0)]), "") == []
