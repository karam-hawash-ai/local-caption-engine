# Changelog

## 1.0.0 (2026-12-01)

Initial public release.

- Three correction layers (Whisper biasing, deterministic glossary rules, optional local LLM polish that keeps
  word timestamps), conservative filler and stutter removal, caption-standard packing, SRT and VTT export.
- Backends: faster-whisper (default, no PyTorch, CPU or NVIDIA GPU) and WhisperX (optional, tighter timing).
- Polish: any OpenAI-compatible local server (Ollama, LM Studio, llama.cpp server) or an embedded GGUF model;
  off by default and skipped gracefully when unavailable.
- `python -m caption_engine` CLI with `doctor`, `--save-config` and `--keep-fillers`.
- Synthetic-voice smoke test, 30 unit tests, and the `local-captions` Claude Code skill with its installer.
