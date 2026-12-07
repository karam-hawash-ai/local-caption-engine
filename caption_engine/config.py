"""Engine configuration (JSON-backed, no heavy imports).

Load order: defaults -> data/config.json (or $CAPTION_ENGINE_CONFIG) -> CLI flags.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import constants as C


@dataclass
class AppConfig:
    # --- transcription ---
    engine: str = "faster-whisper"     # faster-whisper | whisperx
    whisper_model: str = "auto"        # auto = large-v3 on a CUDA GPU, small on CPU; or tiny/base/small/medium/large-v3...
    language: str = "auto"             # "auto" or an ISO code such as "en"
    device: str = "auto"               # auto | cuda | cpu
    compute_type: str = "auto"         # auto | float16 | int8_float16 | int8
    batch_size: int = 8                # whisperx only
    beam_size: int = 5                 # faster-whisper only

    # --- correction ---
    glossary_path: str = ""            # "" = data/glossary.json, falling back to data/glossary.example.json
    bias_context: str = "Spell these terms exactly:"
    llm_backend: str = "none"          # none | openai (any OpenAI-compatible local server, e.g. Ollama) | gguf (embedded llama.cpp)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: str = ""              # only if your local server wants one; never needed for Ollama
    gguf_repo: str = C.DEFAULT_GGUF_REPO
    gguf_quant: str = C.DEFAULT_GGUF_QUANT
    gguf_n_ctx: int = C.DEFAULT_GGUF_N_CTX
    llm_batch_segments: int = 20
    clean_verbatim_enabled: bool = True
    verbatim_mode: str = "conservative"   # conservative
    fillers: list[str] = field(default_factory=lambda: list(C.DEFAULT_FILLERS))

    # --- captions ---
    max_chars_per_line: int = C.MAX_CHARS_PER_LINE
    max_lines: int = C.MAX_LINES
    max_cps: float = C.MAX_CPS
    min_cue_dur: float = C.MIN_CUE_DUR
    max_cue_dur: float = C.MAX_CUE_DUR
    min_cue_gap: float = C.MIN_CUE_GAP

    # --- output ---
    export_srt: bool = True
    export_vtt: bool = False
    output_dir: str = ""               # "" = next to the source file

    @property
    def llm_polish_enabled(self) -> bool:
        return (self.llm_backend or "none").lower() != "none"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AppConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in valid})

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        p = Path(path or C.CONFIG_PATH)
        if p.exists():
            try:
                return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
            except Exception as e:  # a broken config must not be silently ignored
                raise ValueError(f"Could not read config {p}: {e}") from e
        return cls()

    def save(self, path: str | Path | None = None) -> str:
        p = Path(path or C.CONFIG_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return str(p)

    def resolved_language(self) -> str | None:
        return None if self.language in ("", "auto", None) else self.language

    def resolved_glossary_path(self) -> Path:
        if self.glossary_path:
            return Path(self.glossary_path).expanduser()
        if C.GLOSSARY_PATH.exists():
            return C.GLOSSARY_PATH
        return C.GLOSSARY_EXAMPLE_PATH
