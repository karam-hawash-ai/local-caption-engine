"""Project-wide constants, paths, and caption-formatting defaults.

This module has NO heavy dependencies (no torch / qt / whisperx) so it can be imported
from anywhere, including the pure-logic core and unit tests.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths -------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent          # .../caption_engine
PROJECT_ROOT = PACKAGE_DIR.parent                      # kit root (has data/, models/)
# Both folders can be moved with environment variables (see .env.example).
DATA_DIR = Path(os.environ.get("CAPTION_ENGINE_DATA") or PROJECT_ROOT / "data").expanduser()
MODELS_DIR = Path(os.environ.get("CAPTION_ENGINE_MODELS") or PROJECT_ROOT / "models").expanduser()
GLOSSARY_PATH = DATA_DIR / "glossary.json"
GLOSSARY_EXAMPLE_PATH = PROJECT_ROOT / "data" / "glossary.example.json"
CONFIG_PATH = Path(os.environ.get("CAPTION_ENGINE_CONFIG") or DATA_DIR / "config.json").expanduser()

# Keep all model/cache downloads inside ./models so the install is self-contained.
HF_CACHE_DIR = MODELS_DIR / "hf-cache"
GGUF_DIR = MODELS_DIR / "gguf"


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, HF_CACHE_DIR, GGUF_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_local_caches() -> None:
    """Point HuggingFace / Torch caches inside ./models so nothing scatters across the
    user profile and the whole thing stays self-contained.

    MUST be called before importing huggingface_hub / transformers / whisperx.
    """
    ensure_dirs()
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
    os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
    # The Xet transfer protocol can stall on some networks; force standard, resumable HTTPS
    # downloads from Hugging Face instead.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


# --- Supported input formats -------------------------------------------------
SUPPORTED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".wmv"}
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma"}
SUPPORTED_EXTS = SUPPORTED_VIDEO_EXTS | SUPPORTED_AUDIO_EXTS

# --- Caption formatting defaults (YouTube-friendly; BBC/Netflix/TED derived) --
MAX_CHARS_PER_LINE = 42
MAX_LINES = 2
MAX_CPS = 17.0          # reading-speed cap (characters per second)
MIN_CUE_DUR = 1.0       # seconds
MAX_CUE_DUR = 6.0       # seconds
MIN_CUE_GAP = 0.08      # ~2 frames @ 25fps
PAUSE_BREAK = 0.40      # inter-word gap that is a preferred break point
BIG_PAUSE = 0.70        # inter-word gap that forces a new cue

# --- Clean verbatim (Conservative) -------------------------------------------
# Standalone tokens removed as fillers. Discourse markers ("so", "you know", "like")
# are deliberately KEPT in Conservative mode.
DEFAULT_FILLERS = [
    "um", "uh", "er", "ah", "mm", "hmm", "mhm", "umm", "uhh", "eh", "uhm", "erm", "mmm",
]

# --- Canonical correct technical terms (Layer-1 biasing + Layer-3 LLM prompt) -
# Used only when the glossary file has no "terms" list. Put YOUR channel's terms in data/glossary.json.
GLOSSARY_TERMS = ["API", "LLM", "GitHub", "Python", "JavaScript", "ffmpeg", "SRT"]

# --- Default embedded polish model -------------------------------------------
# Selectable presets (label, repo, quant). Smaller = faster first-run download; larger = higher
# correction quality. The 14B is best but ~12 GB; the 7B default is a strong, far smaller balance.
# Apache-2.0 models only (the 3B Qwen2.5 has its own research license, so it is not listed).
MODEL_PRESETS = [
    ("Qwen2.5-1.5B  -  ~1.3 GB  -  fastest (default)", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "q5_k_m"),
    ("Qwen2.5-7B  -  ~4.7 GB  -  better", "Qwen/Qwen2.5-7B-Instruct-GGUF", "q4_k_m"),
    ("Qwen2.5-14B  -  ~12 GB  -  best", "Qwen/Qwen2.5-14B-Instruct-GGUF", "q6_k"),
]
DEFAULT_GGUF_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_GGUF_QUANT = "q5_k_m"
DEFAULT_GGUF_N_CTX = 4096
