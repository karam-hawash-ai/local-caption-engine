"""`python -m caption_engine doctor`: report what is installed and what each layer will use."""
from __future__ import annotations

import importlib.util
import platform
import sys

from . import constants as C
from .core import audio


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def run_doctor(cfg) -> int:
    ok = True

    def line(status, what, detail=""):
        print(f"  [{status:^4}] {what}{(': ' + detail) if detail else ''}")

    print(f"caption_engine doctor  (Python {platform.python_version()}, {platform.system()} {platform.machine()})")
    if sys.version_info < (3, 9):
        line("FAIL", "Python 3.9+ is required")
        ok = False
    else:
        line("ok", "Python version")

    if audio.has_ffmpeg():
        line("ok", "ffmpeg", audio.find_ffmpeg())
    else:
        line("FAIL", "ffmpeg not on PATH", "install it: winget install Gyan.FFmpeg / brew install ffmpeg / apt install ffmpeg")
        ok = False

    if cfg.engine == "faster-whisper":
        if _has("faster_whisper"):
            from .core.asr import CUDA_HINT, cuda_device_count, cuda_libs_ok, resolve_device, resolve_model
            gpus = cuda_device_count()
            try:
                dev = resolve_device(cfg)
                line("ok", "faster-whisper", f"device={dev}, model={resolve_model(cfg, dev)}")
            except RuntimeError as e:
                line("FAIL", "faster-whisper on GPU", f"{e}. Or set the device back to auto: "
                     "python -m caption_engine --save-config --device auto")
                ok = False
            if gpus and not cuda_libs_ok():
                line("WARN", f"{gpus} NVIDIA GPU(s) found but the CUDA libraries are missing, so the CPU is used",
                     f"to use the GPU, {CUDA_HINT}")
        else:
            line("FAIL", "faster-whisper not installed", "pip install -r requirements.txt")
            ok = False
    elif cfg.engine == "whisperx":
        if _has("whisperx"):
            line("ok", "whisperx installed")
        else:
            line("FAIL", "whisperx not installed", "pip install -r requirements-whisperx.txt (see README)")
            ok = False

    gpath = cfg.resolved_glossary_path()
    if gpath.exists():
        from .core.glossary import load_glossary
        g = load_glossary(gpath)
        line("ok", "glossary", f"{gpath} ({len(g.get('terms', []))} terms, {len(g.get('rules', []))} rules)")
    else:
        line("WARN", "glossary file not found", str(gpath))

    backend = (cfg.llm_backend or "none").lower()
    if backend == "none":
        line("info", "LLM polish", "off (llm_backend = none)")
    elif backend == "openai":
        from .core.llm_http import OpenAICompatibleLLM
        problem = OpenAICompatibleLLM(cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key).ping()
        if problem:
            line("WARN", "LLM polish (openai-compatible)", problem + " Captions will be written without polish.")
        else:
            line("ok", "LLM polish (openai-compatible)", f"{cfg.llm_model} at {cfg.llm_base_url}")
    elif backend == "gguf":
        if _has("llama_cpp"):
            line("ok", "LLM polish (embedded GGUF)", f"{cfg.gguf_repo} {cfg.gguf_quant}, cached in {C.GGUF_DIR}")
        else:
            line("WARN", "llama-cpp-python not installed", "pip install -r requirements-gguf.txt, or use --polish openai")

    print(f"  models folder: {C.MODELS_DIR}")
    print(f"  config file:   {C.CONFIG_PATH} ({'exists' if C.CONFIG_PATH.exists() else 'not created yet, defaults in use'})")
    print("RESULT:", "ready" if ok else "not ready (fix the FAIL lines)")
    return 0 if ok else 1
