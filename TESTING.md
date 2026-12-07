# Testing

Date: 2026-12-01. Machine: Windows 11, Python 3.11, ffmpeg 8.1, NVIDIA GPU. macOS/Linux not run: the
code paths are cross-platform (faster-whisper CPU, `say` / `espeak-ng` for the sample voice, ctypes loading of
pip CUDA libraries on Linux), but untested there.

## 1. Unit tests (`python -m pytest -q`)

30 tests pass in about 3 s with no models, GPU or ffmpeg: glossary rules (multi-token, timestamps kept, no false
positives), packing constraints, filler/stutter removal, SRT/VTT export, LLM timestamp remap, an offline
pipeline run (glossary + fake LLM + cleanup + packing + export), the OpenAI-compatible client against a stub
HTTP server on 127.0.0.1 (polish applied, timing kept; unknown model and dead server skip polish), CLI
`--save-config` / `doctor` / missing-input exit code.

## 2. Fresh-folder battle test, following CLAUDE.md

Fresh copy outside the repo, fake home (`HOME`/`USERPROFILE` replaced, `CLAUDE_CONFIG_DIR` and `HF_HOME` unset):
`python -m venv .venv` → `pip install -r requirements.txt -r requirements-dev.txt` (faster-whisper 1.2.1,
ctranslate2 4.9.1; 340 MB) → pytest 30/30 → copy example glossary → `--save-config` → `doctor`
(RESULT: ready) → `scripts/smoke_e2e.py` (Windows System.Speech voice, tiny model on CPU, 3 cues, all four
glossary terms present, timings ordered: SMOKE OK) → `scripts/install_skill.py` into the fake home (engine and
venv paths filled in).

## 3. Bugs found and fixed during the battle test

- **GPU present, CUDA libraries missing**: `doctor` said `device=cuda` and a real run then crashed with
  `cublas64_12.dll is not found`. Now `auto` only picks the GPU when cuBLAS actually loads (otherwise it warns and
  uses the CPU), `--device cuda` fails with the fix in the message, and `doctor` warns.
- **pip-installed CUDA libraries were not found on Windows**: the engine now registers the `nvidia-cublas-cu12`
  / `nvidia-cudnn-cu12` folders itself. Verified: after `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"`
  the same tiny-model run used `device=cuda compute_type=float16` and produced the same captions.
- Hugging Face symlink warning noise on Windows silenced.

## 4. Not tested

- The LLM polish against a real Ollama model (the HTTP path is covered by the stub-server test).
- The embedded GGUF path and the WhisperX path in this kit's packaging (their extra installs were not run here).
- Long files and large-v3 on GPU.

## Also run on Linux (2026-12-07)

Ubuntu, Python 3.13, Node 22: unit tests 30/30 (`python -m pytest -q`).
