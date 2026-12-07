"""Clean verbatim (Conservative) — word-level disfluency removal.

Removes only:
  * standalone filler tokens (um, uh, er, ah, mm, hmm, ...),
  * immediate exact repeats of short function words (stutters: "the the" -> "the"),
  * short abandoned false-start fragments that end on a dash and are then restated.

Discourse markers ("so", "you know", "like") and meaningful content-word repetition are KEPT.
Runs after the LLM polish so it operates on final, timestamped words; dropping a word simply
drops its timestamp (surrounding cue timing absorbs the gap).
"""
from __future__ import annotations

import re

from .. import constants as C
from .models import Segment, Word

_NORM_RE = re.compile(r"[^\w]+", re.UNICODE)
_DASHES = ("-", "—", "–", "--", "―")

# Short function words where an immediate exact repeat is almost always a stutter.
STUTTER_WORDS = {
    "the", "a", "an", "i", "we", "you", "he", "she", "it", "they", "to", "of", "and",
    "but", "that", "this", "is", "was", "in", "on", "for", "so", "my", "your", "with",
    "at", "as", "do", "we're", "i'm", "it's",
}


def _norm(t: str) -> str:
    return _NORM_RE.sub("", t).lower()


def _is_fragment(text: str) -> bool:
    s = text.strip()
    return s.endswith(_DASHES) and len(_norm(s)) >= 1


def remove_fillers(segments: list[Segment], fillers: list[str] | None = None,
                   mode: str = "conservative") -> list[Segment]:
    fset = {f.lower() for f in (fillers or C.DEFAULT_FILLERS)}
    for seg in segments:
        words = seg.words
        if not words:
            continue
        step = _drop_standalone_fillers(words, fset)
        step = _collapse_stutters(step)
        step = _drop_false_starts(step)
        if not step:  # never empty a segment
            step = [max(words, key=lambda w: w.score)]
        seg.words = step
        seg.recompute_bounds()
    return segments


def _drop_standalone_fillers(words: list[Word], fset: set[str]) -> list[Word]:
    out = []
    for w in words:
        nz = _norm(w.text)
        if nz == "":          # stray punctuation / lone dash
            continue
        if nz in fset:         # standalone filler
            continue
        out.append(w)
    return out


def _collapse_stutters(words: list[Word]) -> list[Word]:
    out: list[Word] = []
    for w in words:
        if out:
            prev = out[-1]
            if _norm(prev.text) == _norm(w.text) and _norm(w.text) in STUTTER_WORDS:
                prev.end = max(prev.end, w.end)  # absorb the repeat's span
                continue
        out.append(w)
    return out


def _drop_false_starts(words: list[Word]) -> list[Word]:
    out: list[Word] = []
    n = len(words)
    i = 0
    while i < n:
        w = words[i]
        if _is_fragment(w.text):
            base = _norm(w.text)
            restated = any(_norm(words[j].text) == base for j in range(i + 1, min(i + 4, n)))
            if restated:
                i += 1
                continue
        out.append(w)
        i += 1
    return out
