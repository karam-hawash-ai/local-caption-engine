"""Caption re-segmentation / line-packing.

Packs the flat, ordered, timestamped word stream into subtitle cues that satisfy:
  * <= MAX_LINES lines, <= MAX_CHARS_PER_LINE chars per line (never split a word),
  * reading speed <= MAX_CPS, duration in [MIN_CUE_DUR, MAX_CUE_DUR],
  * breaks preferred at strong punctuation and natural pauses,
  * a minimum gap between consecutive cues.
"""
from __future__ import annotations

from .. import constants as C
from .models import Cue, Word

_STRONG = {".", "!", "?", ";", ":"}
_SOFT = {","}
_TRIM = "\"')]}»”’"


def _last_char(text: str) -> str:
    s = text.rstrip().rstrip(_TRIM)
    return s[-1] if s else ""


def _ends_strong(text: str) -> bool:
    return _last_char(text) in _STRONG


def _wrap(words: list[Word], max_chars: int) -> list[str]:
    """Greedy word-wrap into lines of <= max_chars. Never splits a word."""
    lines: list[str] = []
    cur = ""
    for w in words:
        t = w.text
        if not cur:
            cur = t
        elif len(cur) + 1 + len(t) <= max_chars:
            cur += " " + t
        else:
            lines.append(cur)
            cur = t
    if cur:
        lines.append(cur)
    return lines


def _fits(words: list[Word], cfg) -> bool:
    return len(_wrap(words, cfg.max_chars_per_line)) <= cfg.max_lines


def _plain_len(words: list[Word]) -> int:
    if not words:
        return 0
    return sum(len(w.text) for w in words) + (len(words) - 1)


def pack(words: list[Word], cfg) -> list[Cue]:
    words = [w for w in words if w.text and w.text.strip()]
    if not words:
        return []

    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            over_chars = not _fits(cur + [w], cfg)
            over_dur = (w.end - cur[0].start) > cfg.max_cue_dur
            big_pause = (w.start - cur[-1].end) > C.BIG_PAUSE
            if over_chars or over_dur or big_pause:
                groups.append(cur)
                cur = []
        cur.append(w)
        if _ends_strong(w.text) and _plain_len(cur) >= cfg.max_chars_per_line * 0.5:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    cues = _build_cues(groups, cfg)
    return _postprocess(cues, cfg)


def _build_cues(groups: list[list[Word]], cfg) -> list[Cue]:
    cues: list[Cue] = []
    for g in groups:
        if len(_wrap(g, cfg.max_chars_per_line)) > cfg.max_lines:
            for sub in _split_overflow(g, cfg):
                cues.append(_timed_cue(sub, cfg))
        else:
            cues.append(_timed_cue(g, cfg))
    for i, c in enumerate(cues, start=1):
        c.index = i
    return cues


def _split_overflow(words: list[Word], cfg) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and not _fits(cur + [w], cfg):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def _timed_cue(words: list[Word], cfg) -> Cue:
    lines = _wrap(words, cfg.max_chars_per_line)
    start = words[0].start
    end = words[-1].end
    text_len = sum(len(ln) for ln in lines)
    min_end = start + max(cfg.min_cue_dur, text_len / cfg.max_cps)
    if end < min_end:
        end = min_end
    if end - start > cfg.max_cue_dur:
        end = start + cfg.max_cue_dur
    return Cue(0, start, end, lines)


def _postprocess(cues: list[Cue], cfg) -> list[Cue]:
    for i in range(len(cues) - 1):
        cur, nxt = cues[i], cues[i + 1]
        max_end = nxt.start - cfg.min_cue_gap
        if cur.end > max_end:
            cur.end = max_end
        if cur.end <= cur.start:
            cur.end = max(cur.start + 0.05, min(cur.start + 0.4, nxt.start - cfg.min_cue_gap))
    for i, c in enumerate(cues, start=1):
        c.index = i
    return cues
