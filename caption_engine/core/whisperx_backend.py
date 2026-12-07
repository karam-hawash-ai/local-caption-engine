"""Optional WhisperX backend (install requirements-whisperx.txt): model load with VAD fallback,
transcribe, wav2vec2 forced alignment, and conversion to our Word/Segment data model.

All heavy imports (whisperx/torch) are lazy so importing this module is cheap.
"""
from __future__ import annotations

from pathlib import Path

from .models import Segment, Word


# --- device / compute --------------------------------------------------------
def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(cfg) -> str:
    if cfg.device == "cpu":
        return "cpu"
    if cfg.device == "cuda":
        return "cuda" if cuda_available() else "cpu"
    return "cuda" if cuda_available() else "cpu"


def resolve_compute_type(cfg, device: str) -> str:
    if cfg.compute_type and cfg.compute_type != "auto":
        return cfg.compute_type
    return "float16" if device == "cuda" else "int8"


def empty_cache() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def clear_aligner_cache() -> None:
    """Delete cached wav2vec2 alignment checkpoints (e.g. after a truncated/corrupt download),
    so the next load re-downloads cleanly."""
    import os

    th = os.environ.get("TORCH_HOME")
    if not th:
        return
    ck = Path(th) / "hub" / "checkpoints"
    if not ck.exists():
        return
    for p in ck.glob("*"):
        if p.is_file() and "wav2vec" in p.name.lower():
            try:
                p.unlink()
            except Exception:
                pass


# --- audio -------------------------------------------------------------------
def load_audio(path: str | Path):
    import whisperx
    return whisperx.load_audio(str(path))


# --- model load --------------------------------------------------------------
def load_whisper(cfg, device: str, compute_type: str, initial_prompt: str = "", log=None):
    """Load Whisper via WhisperX, biasing with initial_prompt. Tries explicit kwarg combinations
    from most-featured to minimal, so an unsupported kwarg or VAD backend on a given WhisperX
    version degrades cleanly to a known-good minimal call."""
    import whisperx

    lang = cfg.resolved_language()
    asr = {"initial_prompt": initial_prompt} if initial_prompt else None
    base = dict(device=device, compute_type=compute_type)
    if lang:
        base["language"] = lang

    combos: list[dict] = []
    seen: set = set()
    for vad in ("pyannote", "silero", None):
        for use_asr in (True, False):
            kw = dict(base)
            if vad:
                kw["vad_method"] = vad
            if asr and use_asr:
                kw["asr_options"] = asr
            key = tuple(sorted((k, str(v)) for k, v in kw.items()))
            if key in seen:
                continue
            seen.add(key)
            combos.append(kw)

    last_err: Exception | None = None
    for kw in combos:
        try:
            return whisperx.load_model(cfg.whisper_model, **kw)
        except TypeError as e:
            last_err = e   # an unsupported kwarg → try a simpler combo
            continue
        except Exception as e:
            last_err = e
            if log:
                log(f"[ASR] load attempt failed ({type(e).__name__}: {e}); trying simpler config...")
            continue
    raise RuntimeError(f"Failed to load Whisper model '{cfg.whisper_model}': {last_err}")


def transcribe(model, audio, cfg, log=None) -> dict:
    kwargs = dict(batch_size=int(cfg.batch_size))
    lang = cfg.resolved_language()
    if lang:
        kwargs["language"] = lang
    try:
        return model.transcribe(audio, **kwargs)
    except TypeError:
        return model.transcribe(audio, batch_size=int(cfg.batch_size))


# --- alignment ---------------------------------------------------------------
def load_aligner(language: str, device: str):
    import whisperx
    return whisperx.load_align_model(language_code=language, device=device)


def align(segments: list, align_model, metadata, audio, device: str) -> dict:
    import whisperx
    return whisperx.align(segments, align_model, metadata, audio, device,
                          return_char_alignments=False)


# --- conversion to our data model -------------------------------------------
def _words_from_segment(s: dict) -> list[Word]:
    raw: list[list] = []
    for w in (s.get("words") or []):
        txt = (w.get("word") if w.get("word") is not None else w.get("text") or "")
        txt = str(txt).strip()
        if not txt:
            continue
        score = w.get("score", 1.0)
        try:
            score = float(score) if score is not None else 1.0
        except Exception:
            score = 1.0
        raw.append([txt, w.get("start"), w.get("end"), score])

    seg_start = s.get("start")
    seg_end = s.get("end")

    if not raw:
        text = str(s.get("text") or "").strip()
        toks = text.split()
        if not toks:
            return []
        st = float(seg_start) if seg_start is not None else 0.0
        en = float(seg_end) if seg_end is not None else st
        dur = (en - st) / len(toks) if en > st else 0.0
        return [Word(t, st + i * dur, st + (i + 1) * dur) for i, t in enumerate(toks)]

    n = len(raw)
    # ensure anchors at the ends
    if raw[0][1] is None:
        raw[0][1] = float(seg_start) if seg_start is not None else 0.0
    if raw[-1][2] is None:
        raw[-1][2] = float(seg_end) if seg_end is not None else raw[0][1]

    # pass A: forward-fill missing starts
    prev_end = raw[0][1]
    for i in range(n):
        if raw[i][1] is None:
            raw[i][1] = prev_end
        if raw[i][2] is not None:
            prev_end = raw[i][2]
        else:
            prev_end = raw[i][1]
    # pass B: fill missing ends from the next start
    for i in range(n):
        if raw[i][2] is None:
            nxt = raw[i + 1][1] if i + 1 < n else None
            raw[i][2] = nxt if nxt is not None else raw[i][1]

    words: list[Word] = []
    for txt, st, en, sc in raw:
        st = float(st)
        en = float(en)
        if en < st:
            en = st
        words.append(Word(txt, st, en, sc))
    return words


def to_segments(aligned: dict) -> list[Segment]:
    segments: list[Segment] = []
    for s in aligned.get("segments", []) or []:
        words = _words_from_segment(s)
        if not words:
            continue
        seg = Segment(
            start=float(s.get("start") or words[0].start),
            end=float(s.get("end") or words[-1].end),
            text=str(s.get("text") or "").strip(),
            words=words,
        )
        seg.recompute_bounds()
        segments.append(seg)
    return segments
