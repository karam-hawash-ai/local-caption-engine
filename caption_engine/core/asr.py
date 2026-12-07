"""Speech recognition front end: picks the backend and returns our Segment/Word model.

Backends:
  * faster-whisper (default): pip-installable, no PyTorch, runs on CPU or an NVIDIA GPU (CUDA 12 +
    cuDNN 9). Word timestamps come from Whisper's own cross-attention alignment.
  * whisperx (optional, best word timing): faster-whisper + wav2vec2 forced alignment; needs PyTorch.

Layer 1 of the correction system (glossary biasing) happens here: the glossary terms are passed as
Whisper's initial prompt (and as hotwords where the backend supports them).
"""
from __future__ import annotations

from .models import Segment, Word


CUDA_HINT = ("install the CUDA 12 cuBLAS and cuDNN 9 libraries: pip install nvidia-cublas-cu12 "
             "\"nvidia-cudnn-cu12==9.*\" (inside the venv), or the CUDA 12 toolkit + cuDNN 9 system-wide")


def cuda_device_count() -> int:
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def _register_pip_cuda_libs() -> None:
    """Make CUDA libraries installed with pip (nvidia-cublas-cu12, nvidia-cudnn-cu12) loadable."""
    import ctypes
    import importlib.util
    import os
    from pathlib import Path

    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if not spec or not spec.submodule_search_locations:
            continue
        root = Path(list(spec.submodule_search_locations)[0])
        if os.name == "nt":
            libdir = root / "bin"
            if libdir.is_dir():
                os.add_dll_directory(str(libdir))
                os.environ["PATH"] = str(libdir) + os.pathsep + os.environ.get("PATH", "")
        else:
            libdir = root / "lib"
            for so in sorted(libdir.glob("lib*.so*")) if libdir.is_dir() else []:
                try:
                    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def cuda_libs_ok() -> bool:
    """True when the cuBLAS 12 library ctranslate2 needs can actually be loaded."""
    import ctypes
    import os

    _register_pip_cuda_libs()
    names = ["cublas64_12.dll"] if os.name == "nt" else ["libcublas.so.12", "libcublas.so"]
    for n in names:
        try:
            ctypes.CDLL(n)
            return True
        except OSError:
            continue
    return False


def resolve_device(cfg, log=None) -> str:
    if cfg.device == "cpu":
        return "cpu"
    if cfg.engine == "whisperx":
        from . import whisperx_backend as wx
        return "cuda" if wx.cuda_available() else "cpu"
    if cuda_device_count() == 0:
        return "cpu"
    if cuda_libs_ok():
        return "cuda"
    if cfg.device == "cuda":
        raise RuntimeError(f"An NVIDIA GPU is present but its CUDA libraries are missing: {CUDA_HINT}")
    if log:
        log(f"[WARN] NVIDIA GPU found but CUDA libraries are missing, so using the CPU. To use the GPU, {CUDA_HINT}.")
    return "cpu"


def resolve_compute_type(cfg, device: str) -> str:
    if cfg.compute_type and cfg.compute_type != "auto":
        return cfg.compute_type
    return "float16" if device == "cuda" else "int8"


def resolve_model(cfg, device: str) -> str:
    if cfg.whisper_model and cfg.whisper_model != "auto":
        return cfg.whisper_model
    return "large-v3" if device == "cuda" else "small"


def run_asr(wav_path: str, cfg, initial_prompt: str = "", hotwords: str = "", log=None):
    """Transcribe a 16 kHz mono WAV. Returns (segments, language, device)."""
    log = log or (lambda *_: None)
    device = resolve_device(cfg, log)
    compute = resolve_compute_type(cfg, device)
    model_name = resolve_model(cfg, device)
    log(f"[ENV] engine={cfg.engine} model={model_name} device={device} compute_type={compute}")
    if device == "cpu":
        log("[WARN] No CUDA GPU in use: transcription runs on the CPU (fine for short clips, slow for long ones).")

    if cfg.engine == "whisperx":
        return _run_whisperx(wav_path, cfg, model_name, device, compute, initial_prompt, log) + (device,)
    if cfg.engine != "faster-whisper":
        raise ValueError(f"Unknown engine '{cfg.engine}'. Use faster-whisper or whisperx.")
    return _run_faster_whisper(wav_path, cfg, model_name, device, compute, initial_prompt, hotwords, log) + (device,)


def _run_faster_whisper(wav_path, cfg, model_name, device, compute, initial_prompt, hotwords, log):
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError("faster-whisper is not installed. Run: pip install -r requirements.txt") from e
    from .. import constants as C

    C.ensure_dirs()
    log(f"[ASR] loading {model_name} (first run downloads it into {C.MODELS_DIR / 'whisper'})")
    model = WhisperModel(model_name, device=device, compute_type=compute,
                         download_root=str(C.MODELS_DIR / "whisper"))
    kwargs = dict(
        language=cfg.resolved_language(),
        beam_size=int(cfg.beam_size),
        word_timestamps=True,
        vad_filter=True,
        initial_prompt=initial_prompt or None,
    )
    if hotwords:
        kwargs["hotwords"] = hotwords
    try:
        seg_iter, info = model.transcribe(wav_path, **kwargs)
    except TypeError:  # older faster-whisper without hotwords
        kwargs.pop("hotwords", None)
        seg_iter, info = model.transcribe(wav_path, **kwargs)

    segments: list[Segment] = []
    for s in seg_iter:  # generator: transcription happens while iterating
        words = []
        for w in (s.words or []):
            txt = (w.word or "").strip()
            if txt:
                words.append(Word(txt, float(w.start), max(float(w.end), float(w.start)),
                                  float(getattr(w, "probability", 1.0) or 1.0)))
        if not words:
            toks = (s.text or "").split()
            if not toks:
                continue
            dur = (s.end - s.start) / len(toks) if s.end > s.start else 0.0
            words = [Word(t, s.start + i * dur, s.start + (i + 1) * dur) for i, t in enumerate(toks)]
        seg = Segment(float(s.start), float(s.end), (s.text or "").strip(), words)
        seg.recompute_bounds()
        segments.append(seg)
    language = getattr(info, "language", None) or cfg.resolved_language() or "en"
    log(f"[ASR] language={language}, {len(segments)} segments")
    return segments, language


def _run_whisperx(wav_path, cfg, model_name, device, compute, initial_prompt, log):
    from . import whisperx_backend as tx

    audio_arr = tx.load_audio(wav_path)
    cfg_model = cfg.whisper_model
    cfg.whisper_model = model_name
    try:
        wmodel = tx.load_whisper(cfg, device, compute, initial_prompt=initial_prompt, log=log)
    finally:
        cfg.whisper_model = cfg_model
    result = tx.transcribe(wmodel, audio_arr, cfg, log=log)
    language = result.get("language") or cfg.resolved_language() or "en"
    log(f"[ASR] language={language}, {len(result.get('segments', []))} raw segments")
    del wmodel
    tx.empty_cache()

    for attempt in (1, 2):
        try:
            amodel, ameta = tx.load_aligner(language, device)
            aligned = tx.align(result["segments"], amodel, ameta, audio_arr, device)
            del amodel
            tx.empty_cache()
            return tx.to_segments(aligned), language
        except Exception as e:
            msg = str(e)
            corrupt = any(s in msg for s in ("central directory", "PytorchStreamReader", "invalid load key",
                                             "zip archive", "EOFError", "unexpected EOF"))
            if attempt == 1 and corrupt:
                log(f"[ALIGN][WARN] alignment model looks corrupt ({e}); clearing the cache and retrying")
                tx.clear_aligner_cache()
                continue
            log(f"[ALIGN][WARN] alignment failed ({type(e).__name__}: {e}); using segment-level timing")
            return tx.to_segments({"segments": result.get("segments", [])}), language
    return tx.to_segments({"segments": result.get("segments", [])}), language
