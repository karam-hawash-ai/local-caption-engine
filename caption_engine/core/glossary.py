"""Layer 2 — deterministic glossary correction (multi-token aware).

Maps known mistranscriptions to the correct term, case-insensitively, operating on the
word-token stream so it can fix things spanning several Whisper tokens, e.g.
``"N 10 N" / "NA10N" / "naten" -> "n8n"``. Timestamps of the matched run are preserved and
carried onto the replacement word(s).

Also provides ``bias_prompt`` / ``hotwords`` for Layer 1 (Whisper ``initial_prompt`` biasing).

The seed glossary is intentionally CONSERVATIVE: only clearly-mechanical mistranscriptions
(numeric forms, spaced-out acronyms, casing, product names) are mapped here, so we never corrupt
ordinary English words. Context-sensitive fixes are left to the LLM polish layer.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .. import constants as C
from .models import Segment, Word

_PUNCT_RE = re.compile(r"[^\w']+", re.UNICODE)


def _norm(tok: str) -> str:
    """Normalize a token for matching: drop surrounding punctuation, lowercase."""
    return _PUNCT_RE.sub("", tok).lower()


def load_glossary(path: str | Path | None = None) -> dict:
    p = Path(path) if path else (C.GLOSSARY_PATH if C.GLOSSARY_PATH.exists() else C.GLOSSARY_EXAMPLE_PATH)
    data: dict = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("terms", list(C.GLOSSARY_TERMS))
    data.setdefault("rules", [])
    return data


def bias_prompt(glossary: dict, context: str = "Spell these terms exactly:") -> str:
    """Layer 1: a short context sentence of correct terms for Whisper's initial_prompt."""
    terms = glossary.get("terms") or C.GLOSSARY_TERMS
    terms = [t for t in terms if t]
    if not terms:
        return ""
    return f"{context.strip()} " + ", ".join(terms) + "."


def hotwords(glossary: dict) -> str:
    """The same terms as a plain hotword string (faster-whisper's `hotwords` option)."""
    return " ".join(t for t in (glossary.get("terms") or []) if t)


def _build_variant_index(glossary: dict) -> list[tuple[list[str], str]]:
    """Return (variant_norm_tokens, correct_text) pairs, longest-variant first."""
    index: list[tuple[list[str], str]] = []
    for rule in glossary.get("rules", []):
        correct = (rule or {}).get("correct")
        if not correct:
            continue
        for variant in rule.get("variants", []) or []:
            toks = [_norm(t) for t in str(variant).split()]
            toks = [t for t in toks if t]
            if toks:
                index.append((toks, str(correct)))
    index.sort(key=lambda x: len(x[0]), reverse=True)
    return index


def _make_words(text: str, start: float, end: float, score: float = 1.0) -> list[Word]:
    parts = text.split()
    if not parts:
        return []
    if len(parts) == 1 or end <= start:
        return [Word(text, start, end, score)]
    dur = (end - start) / len(parts)
    return [Word(p, start + i * dur, start + (i + 1) * dur, score) for i, p in enumerate(parts)]


def apply(segments: list[Segment], glossary: dict) -> list[Segment]:
    """Apply deterministic corrections in place; returns the same list for chaining."""
    index = _build_variant_index(glossary)
    if not index:
        return segments
    for seg in segments:
        words = seg.words
        if not words:
            continue
        norms = [_norm(w.text) for w in words]
        out: list[Word] = []
        i, n = 0, len(words)
        while i < n:
            matched = False
            for toks, correct in index:
                L = len(toks)
                if i + L <= n and norms[i:i + L] == toks:
                    start = words[i].start
                    end = words[i + L - 1].end
                    score = min((words[j].score for j in range(i, i + L)), default=1.0)
                    out.extend(_make_words(correct, start, end, score))
                    i += L
                    matched = True
                    break
            if not matched:
                out.append(words[i])
                i += 1
        seg.words = out
        seg.recompute_bounds()
    return segments
