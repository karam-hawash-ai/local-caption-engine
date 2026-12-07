"""SRT / VTT serialization + a small SRT parser used by the verification harness."""
from __future__ import annotations

import re
from pathlib import Path

from .models import Cue


def _fmt(t: float, sep: str) -> str:
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def fmt_srt_ts(t: float) -> str:
    return _fmt(t, ",")


def fmt_vtt_ts(t: float) -> str:
    return _fmt(t, ".")


def write_srt(cues: list[Cue], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    for i, c in enumerate(cues, start=1):
        out.append(str(i))
        out.append(f"{fmt_srt_ts(c.start)} --> {fmt_srt_ts(c.end)}")
        out.extend(c.lines if c.lines else [""])
        out.append("")
    # UTF-8 with BOM for maximum legacy-player compatibility.
    path.write_text("\n".join(out).rstrip("\n") + "\n", encoding="utf-8-sig")
    return str(path)


def write_vtt(cues: list[Cue], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out: list[str] = ["WEBVTT", ""]
    for i, c in enumerate(cues, start=1):
        out.append(str(i))
        out.append(f"{fmt_vtt_ts(c.start)} --> {fmt_vtt_ts(c.end)}")
        out.extend(c.lines if c.lines else [""])
        out.append("")
    path.write_text("\n".join(out).rstrip("\n") + "\n", encoding="utf-8")
    return str(path)


def unique_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.exists():
        return path
    stem, suf, parent = path.stem, path.suffix, path.parent
    i = 1
    while True:
        cand = parent / f"{stem} ({i}){suf}"
        if not cand.exists():
            return cand
        i += 1


def output_paths(source: str | Path, output_dir: str | Path | None,
                 srt: bool = True, vtt: bool = False) -> dict[str, Path]:
    source = Path(source)
    base_dir = Path(output_dir) if output_dir else source.parent
    base = base_dir / source.stem
    paths: dict[str, Path] = {}
    if srt:
        paths["srt"] = unique_path(base.with_suffix(".srt"))
    if vtt:
        paths["vtt"] = unique_path(base.with_suffix(".vtt"))
    return paths


# --- parsing (verification / tests) -----------------------------------------
_TS = re.compile(r"(\d\d):(\d\d):(\d\d)[.,](\d{1,3})")


def _parse_ts(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(f"bad timestamp: {s!r}")
    h, mm, ss, ms = m.groups()
    return int(h) * 3600 + int(mm) * 60 + int(ss) + int(ms.ljust(3, "0")) / 1000.0


def parse_srt(path: str | Path) -> list[dict]:
    raw = Path(path).read_text(encoding="utf-8-sig")
    cues: list[dict] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = [ln for ln in block.splitlines()]
        if len(lines) < 2:
            continue
        try:
            idx = int(lines[0].strip())
        except ValueError:
            continue
        m = re.search(r"(.+?)\s*-->\s*(.+)", lines[1])
        if not m:
            continue
        cues.append({
            "index": idx,
            "start": _parse_ts(m.group(1)),
            "end": _parse_ts(m.group(2)),
            "lines": [ln for ln in lines[2:]],
        })
    return cues
