"""Local caption engine: audio/video in, clean caption-ready SRT/VTT out, fully on-device.

Whisper (faster-whisper or WhisperX) with glossary biasing, deterministic glossary correction,
optional local-LLM polish that keeps word timestamps, filler/stutter removal, and caption packing
(line length, reading speed, cue duration). No cloud APIs.
"""

__version__ = "1.0.0"
