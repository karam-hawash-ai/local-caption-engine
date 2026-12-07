from caption_engine.config import AppConfig
from caption_engine.core import segment
from caption_engine.core.models import Word


def _stream(n, word="word", dur=0.3, gap=0.05):
    words = []
    t = 0.0
    for i in range(n):
        words.append(Word(f"{word}{i % 7}", t, t + dur))
        t += dur + gap
    return words


def test_cue_constraints():
    cfg = AppConfig()
    cues = segment.pack(_stream(80), cfg)
    assert cues, "expected at least one cue"
    for c in cues:
        assert 1 <= len(c.lines) <= cfg.max_lines
        for ln in c.lines:
            assert len(ln) <= cfg.max_chars_per_line
        assert c.end > c.start
        assert (c.end - c.start) <= cfg.max_cue_dur + 1e-6


def test_indices_contiguous_and_no_overlap():
    cfg = AppConfig()
    cues = segment.pack(_stream(60), cfg)
    for i, c in enumerate(cues, start=1):
        assert c.index == i
    for a, b in zip(cues, cues[1:]):
        assert b.start >= a.end - 1e-6   # gap enforced, no overlap


def test_never_splits_a_word():
    cfg = AppConfig()
    long_word = "supercalifragilisticexpialidocious"  # < 42 chars
    words = [Word(long_word, i * 0.5, i * 0.5 + 0.4) for i in range(6)]
    cues = segment.pack(words, cfg)
    for c in cues:
        for ln in c.lines:
            # every line is whole words joined by spaces
            assert all(tok == long_word for tok in ln.split())


def test_empty_input():
    assert segment.pack([], AppConfig()) == []
