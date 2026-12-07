"""Embedded GGUF model management: download/cache, llama singleton, GPU-offload verification.

All downloads land inside ./models so the install is self-contained. The GGUF is loaded once
and kept resident for the whole session (re-used across files).
"""
from __future__ import annotations

import atexit
import contextlib
import os
import re
import sys
import tempfile
from pathlib import Path

from .. import constants as C

_LLM = None          # cached llama_cpp.Llama instance
_LLM_KEY = None      # (repo, quant, n_ctx) the cached instance was built with

_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers?\s+to\s+GPU", re.IGNORECASE)


@atexit.register
def _close_llm_at_exit():
    """Close the llama model before interpreter teardown, avoiding a noisy (harmless)
    'NoneType object is not callable' from Llama.__del__ during shutdown GC."""
    global _LLM
    try:
        if _LLM is not None and hasattr(_LLM, "close"):
            _LLM.close()
    except Exception:
        pass
    _LLM = None


# --- low-level helpers -------------------------------------------------------
@contextlib.contextmanager
def _capture_c_stderr():
    """Redirect OS-level fd 2 (stderr) to a temp file so we can read llama.cpp's C-level
    load log (where the 'offloaded N/N layers to GPU' line is printed)."""
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile(mode="w+b")
    try:
        sys.stderr.flush()
        os.dup2(tmp.fileno(), 2)
        yield tmp
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


def parse_offload(text: str) -> tuple[int, int] | None:
    m = None
    for m in _OFFLOAD_RE.finditer(text or ""):
        pass  # keep the last match (final summary line)
    return (int(m.group(1)), int(m.group(2))) if m else None


def llama_supports_gpu() -> bool | None:
    """True/False if we can tell whether llama-cpp-python was built with GPU offload; None if unknown."""
    try:
        import llama_cpp
    except Exception:
        return None
    fn = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if fn is None:
        inner = getattr(llama_cpp, "llama_cpp", None)
        fn = getattr(inner, "llama_supports_gpu_offload", None)
    try:
        return bool(fn()) if fn else None
    except Exception:
        return None


# --- GGUF download / resolution ---------------------------------------------
def _strip_shard(name: str) -> str:
    base = re.sub(r"\.gguf$", "", name, flags=re.IGNORECASE)
    return re.sub(r"-\d{3,5}-of-\d{3,5}$", "", base, flags=re.IGNORECASE)


def _matches_quant(filename: str, quant: str) -> bool:
    """True only if the quant is an exact dash-delimited segment of the filename.

    Prevents 'q6_k' from also matching 'q6_k_l' / 'q6_k_m' (different quants) — a bare
    substring test would mix shards across quants.
    """
    stem = _strip_shard(Path(filename).name)
    segments = [s.lower() for s in stem.split("-")]
    return quant.lower() in segments


def _local_gguf(quant: str) -> list[str]:
    if not C.GGUF_DIR.exists():
        return []
    return sorted(str(p) for p in C.GGUF_DIR.rglob("*.gguf") if _matches_quant(p.name, quant))


def _first_shard(paths: list[str]) -> str:
    for p in paths:
        if re.search(r"-0*1-of-\d+\.gguf$", os.path.basename(p), re.IGNORECASE):
            return p
    return sorted(paths)[0]


def ensure_gguf(repo: str, quant: str, log=None) -> str:
    """Ensure the GGUF (all shards for the quant) is present locally; return the first shard path."""
    C.ensure_dirs()
    local = _local_gguf(quant)
    if local:
        if log:
            log(f"[LLM] using cached GGUF ({len(local)} file(s)) for quant '{quant}'")
        return _first_shard(local)

    from huggingface_hub import hf_hub_download, list_repo_files
    if log:
        log(f"[LLM] resolving '{quant}' GGUF in {repo} (first run downloads it, 1 to 12 GB depending on the model).")
    files = list_repo_files(repo)
    cands = sorted(f for f in files if f.lower().endswith(".gguf") and _matches_quant(f, quant))
    if not cands:
        avail = [f for f in files if f.lower().endswith(".gguf")]
        raise FileNotFoundError(
            f"No GGUF for quant '{quant}' in {repo}. Available: {avail}")
    paths: list[str] = []
    for f in cands:
        if log:
            log(f"[LLM] downloading {f} ...")
        p = hf_hub_download(repo_id=repo, filename=f, local_dir=str(C.GGUF_DIR))
        paths.append(p)
    return _first_shard(paths)


# --- llama lifecycle ---------------------------------------------------------
def get_llm(config, log=None):
    """Return a resident llama_cpp.Llama (singleton), or None on any failure (graceful)."""
    global _LLM, _LLM_KEY
    key = (config.gguf_repo, config.gguf_quant, int(config.gguf_n_ctx))
    if _LLM is not None and _LLM_KEY == key:
        return _LLM

    # Import torch FIRST. On Windows the CUDA build of llama-cpp-python resolves its CUDA
    # runtime dependencies (cudart/cublas) from torch's bundled lib directory, which torch
    # registers (os.add_dll_directory) only on import. Importing llama_cpp before torch makes
    # llama.dll fail to load its dependencies.
    n_gpu_layers = -1
    try:
        import torch
        if not torch.cuda.is_available():
            n_gpu_layers = 0
            if log:
                log("[LLM][WARN] CUDA unavailable — loading model on CPU (slow).")
    except Exception:
        pass

    try:
        from llama_cpp import Llama
    except Exception as e:
        if log:
            log(f"[LLM][WARN] llama-cpp-python not importable: {e}. Skipping polish.")
        return None

    supports = llama_supports_gpu()
    if supports is False and n_gpu_layers != 0:
        if log:
            log("[LLM][WARN] llama-cpp-python was built WITHOUT GPU support — will run on CPU. "
                "Reinstall the CUDA build of llama-cpp-python if you want GPU speed.")

    try:
        model_path = ensure_gguf(config.gguf_repo, config.gguf_quant, log=log)
    except Exception as e:
        if log:
            log(f"[LLM][WARN] GGUF unavailable: {e}. Falling back to glossary-only output.")
        return None

    captured = ""
    llm = None
    try:
        with _capture_c_stderr() as tmp:
            try:
                llm = Llama(
                    model_path=str(model_path),
                    n_gpu_layers=n_gpu_layers,
                    n_ctx=int(config.gguf_n_ctx),
                    verbose=True,
                )
            finally:
                # Read the captured C-level log BEFORE leaving the context, so we still have
                # diagnostics even when the load raised (the case where they matter most).
                try:
                    sys.stderr.flush()
                    tmp.flush()
                    tmp.seek(0)
                    captured = tmp.read().decode("utf-8", "replace")
                except Exception:
                    pass
    except Exception as e:
        if log:
            log(f"[LLM][WARN] failed to load model: {e}. Falling back to glossary-only output.")
            if captured:
                log(captured[-800:])
        return None

    off = parse_offload(captured)
    if off:
        n_off, n_total = off
        if log:
            log(f"[LLM] offloaded {n_off}/{n_total} layers to GPU")
        if n_gpu_layers != 0 and n_off == 0:
            if log:
                log("[LLM][WARN] Model fell back to CPU (0 layers on GPU). Polish will be slow — "
                    "verify the CUDA build of llama-cpp-python.")
        elif n_gpu_layers != 0 and n_off < n_total:
            if log:
                log(f"[LLM][WARN] Only {n_off}/{n_total} layers on GPU (VRAM limit?). Continuing.")
    elif log:
        log("[LLM] loaded (could not confirm GPU offload from logs).")

    _LLM = llm
    _LLM_KEY = key
    return _LLM


def unload_llm() -> None:
    global _LLM, _LLM_KEY
    _LLM = None
    _LLM_KEY = None
    try:
        import gc
        gc.collect()
    except Exception:
        pass
