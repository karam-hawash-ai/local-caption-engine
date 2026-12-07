"""End-to-end orchestrator. Pure logic where possible; heavy ML modules are imported lazily.

    audio/video -> 16 kHz WAV -> Whisper (Layer 1: glossary biasing) -> glossary rules (Layer 2)
    -> optional local LLM polish (Layer 3, keeps word timestamps) -> filler/stutter removal
    -> caption packing -> SRT / VTT

Used by the CLI (`python -m caption_engine`) and importable from your own code.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from .. import constants as C
from ..config import AppConfig
from . import audio
from . import export
from . import glossary as gloss
from . import segment as segmod
from . import verbatim
from .models import Cue, Segment


class PipelineCancelled(Exception):
    pass


def _noop(*_a, **_k):
    return None


def get_llm(cfg: AppConfig, log=None):
    """The polish model for cfg.llm_backend, or None (polish skipped) when unavailable."""
    backend = (cfg.llm_backend or "none").lower()
    if backend == "none":
        return None
    if backend == "openai":
        from .llm_http import get_http_llm
        return get_http_llm(cfg, log=log)
    if backend == "gguf":
        from . import model_manager
        return model_manager.get_llm(cfg, log=log)
    raise ValueError(f"Unknown llm_backend '{cfg.llm_backend}'. Use none, openai or gguf.")


def postprocess(segments: list[Segment], cfg: AppConfig, glossary: dict, llm=None,
                log=None, should_cancel=None, progress=None) -> list[Cue]:
    """Layers 2 and 3, clean verbatim and packing. Pure logic apart from the optional LLM call."""
    log = log or _noop
    gloss.apply(segments, glossary)                                     # Layer 2
    if llm is not None:                                                 # Layer 3
        from . import llm_polish
        llm_polish.polish(llm, segments, glossary.get("terms", C.GLOSSARY_TERMS), cfg,
                          log=log, should_cancel=should_cancel, progress=progress)
    if cfg.clean_verbatim_enabled:
        verbatim.remove_fillers(segments, cfg.fillers, cfg.verbatim_mode)
    return segmod.pack([w for s in segments for w in s.words], cfg)


def run_pipeline(input_path, cfg: AppConfig | None = None, *,
                 progress=None, stage=None, log=None, should_cancel=None, out_path=None) -> list[str]:
    """Transcribe one file and write the caption file(s). Returns the written paths."""
    cfg = cfg or AppConfig.load()
    progress = progress or _noop
    stage = stage or _noop
    log = log or _noop
    should_cancel = should_cancel or (lambda: False)

    def ck():
        if should_cancel():
            raise PipelineCancelled()

    C.setup_local_caches()
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    if src.suffix.lower() not in C.SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file type '{src.suffix}'. Supported: {sorted(C.SUPPORTED_EXTS)}")
    if not audio.has_ffmpeg():
        raise audio.FfmpegMissingError("ffmpeg not found on PATH. Install it (see README) and retry.")

    gpath = cfg.resolved_glossary_path()
    glossary = gloss.load_glossary(gpath)
    log(f"[GLOSSARY] {gpath} ({len(glossary.get('terms', []))} terms, {len(glossary.get('rules', []))} rules)")
    tmpdir: str | None = None
    try:
        stage("Extracting audio")
        progress(2)
        if audio.is_wav_16k_mono(src):
            wav = str(src)
        else:
            tmpdir = tempfile.mkdtemp(prefix="captions_")
            wav = str(Path(tmpdir) / "audio.wav")
            audio.extract_wav(src, wav, log=log)
        dur = audio.probe_duration(wav)
        if dur:
            log(f"[AUDIO] duration ~{dur:.1f}s")
        progress(5)
        ck()

        stage("Transcribing")
        from .asr import run_asr
        segments, _language, _device = run_asr(
            wav, cfg, initial_prompt=gloss.bias_prompt(glossary, cfg.bias_context),
            hotwords=gloss.hotwords(glossary), log=log)
        if not segments:
            raise RuntimeError("No speech was transcribed from this file.")
        progress(60)
        ck()

        llm = None
        if cfg.llm_polish_enabled:
            stage("Loading the polish model")
            llm = get_llm(cfg, log=log)
        else:
            log("[LLM] polish off (llm_backend = none).")

        stage("Correcting and packing captions")
        cues = postprocess(segments, cfg, glossary, llm, log=log, should_cancel=should_cancel,
                           progress=lambda d, t: progress(60 + int(30 * d / max(1, t))))
        if not cues:
            raise RuntimeError("Nothing to export after processing.")
        progress(95)

        stage("Exporting")
        written: list[str] = []
        if out_path:
            out = Path(out_path)
            if out.suffix.lower() == ".vtt":
                written.append(export.write_vtt(cues, out))
            else:
                written.append(export.write_srt(cues, out))
                if cfg.export_vtt:
                    written.append(export.write_vtt(cues, out.with_suffix(".vtt")))
        else:
            outs = export.output_paths(src, cfg.output_dir or None, srt=cfg.export_srt, vtt=cfg.export_vtt)
            if "srt" in outs:
                written.append(export.write_srt(cues, outs["srt"]))
            if "vtt" in outs:
                written.append(export.write_vtt(cues, outs["vtt"]))
        progress(100)
        log("[DONE] wrote: " + "; ".join(written))
        return written
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
