"""Lightweight data model shared across the whole pipeline. No heavy dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    """A single word with its aligned timestamps (seconds)."""
    text: str
    start: float
    end: float
    score: float = 1.0


@dataclass
class Segment:
    """A transcription segment (roughly a sentence) with word-level timing."""
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def recompute_bounds(self) -> None:
        timed = [w for w in self.words if w.end > w.start]
        if timed:
            self.start = min(w.start for w in timed)
            self.end = max(w.end for w in timed)
        self.text = " ".join(w.text for w in self.words).strip()


@dataclass
class Cue:
    """A final caption unit (1-2 lines) ready for SRT/VTT serialization."""
    index: int
    start: float
    end: float
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def char_count(self) -> int:
        return sum(len(ln) for ln in self.lines)

    @property
    def duration(self) -> float:
        return self.end - self.start
