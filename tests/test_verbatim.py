from caption_engine.core import verbatim
from caption_engine.core.models import Segment, Word


def _seg(words):
    w = [Word(t, i * 1.0, i * 1.0 + 0.5) for i, t in enumerate(words)]
    s = Segment(0, 0, "", w)
    s.recompute_bounds()
    return s


def test_removes_standalone_fillers():
    s = _seg(["so", "um", "I", "uh", "think"])
    verbatim.remove_fillers([s])
    assert [w.text for w in s.words] == ["so", "I", "think"]


def test_keeps_discourse_markers():
    s = _seg(["you", "know", "it", "works"])
    verbatim.remove_fillers([s])
    assert [w.text for w in s.words] == ["you", "know", "it", "works"]


def test_collapses_function_word_stutter():
    s = _seg(["the", "the", "cat"])
    verbatim.remove_fillers([s])
    assert [w.text for w in s.words] == ["the", "cat"]


def test_does_not_collapse_content_word_repeat():
    s = _seg(["very", "very", "good"])
    verbatim.remove_fillers([s])
    assert [w.text for w in s.words] == ["very", "very", "good"]


def test_never_empties_segment():
    s = _seg(["um", "uh"])
    verbatim.remove_fillers([s])
    assert len(s.words) >= 1
