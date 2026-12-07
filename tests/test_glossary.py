from caption_engine.core import glossary
from caption_engine.core.models import Segment, Word


def _seg(words):
    w = [Word(t, i * 1.0, i * 1.0 + 0.5) for i, t in enumerate(words)]
    s = Segment(0, 0, "", w)
    s.recompute_bounds()
    return s


def test_multitoken_n8n_preserves_timestamps():
    gl = {"terms": [], "rules": [{"correct": "n8n", "variants": ["N 10 N"]}]}
    seg = _seg(["N", "10", "N"])
    glossary.apply([seg], gl)
    assert [w.text for w in seg.words] == ["n8n"]
    assert seg.words[0].start == 0.0
    assert abs(seg.words[0].end - 2.5) < 1e-6   # end of the 3rd original token


def test_spaced_acronym_casing():
    gl = {"terms": [], "rules": [{"correct": "API", "variants": ["a p i"]}]}
    seg = _seg(["a", "p", "i"])
    glossary.apply([seg], gl)
    assert [w.text for w in seg.words] == ["API"]


def test_multiword_correct_splits_into_words():
    gl = {"terms": [], "rules": [{"correct": "Claude Code", "variants": ["cloud code"]}]}
    seg = _seg(["cloud", "code"])
    glossary.apply([seg], gl)
    assert [w.text for w in seg.words] == ["Claude", "Code"]


def test_no_false_positive_on_plain_words():
    gl = {"terms": [], "rules": [{"correct": "n8n", "variants": ["N 10 N"]}]}
    seg = _seg(["the", "cat", "sat"])
    glossary.apply([seg], gl)
    assert [w.text for w in seg.words] == ["the", "cat", "sat"]


def test_punctuation_insensitive_match():
    gl = {"terms": [], "rules": [{"correct": "MCP", "variants": ["m c p"]}]}
    seg = _seg(["m,", "c,", "p."])
    glossary.apply([seg], gl)
    assert seg.words[0].text == "MCP"
