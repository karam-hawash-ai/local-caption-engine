"""Command line entry point.

    python -m caption_engine --input talk.mp4                      # writes talk.srt next to it
    python -m caption_engine --input talk.mp4 --out captions/talk.srt --vtt
    python -m caption_engine --input talk.mp4 --polish openai --llm-model qwen2.5:1.5b
    python -m caption_engine doctor                                # check what is installed
    python -m caption_engine --save-config --max-chars 36          # persist settings to data/config.json
"""
from __future__ import annotations

import argparse
import sys

from . import constants as C
from .config import AppConfig


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m caption_engine",
                                 description="Local audio/video -> clean caption file (SRT/VTT).")
    ap.add_argument("command", nargs="?", choices=["run", "doctor"], default="run")
    ap.add_argument("--input", help="audio or video file")
    ap.add_argument("--out", help="exact output path (.srt or .vtt); default: next to the input")
    ap.add_argument("--config", help=f"config JSON (default {C.CONFIG_PATH})")
    ap.add_argument("--glossary", help="glossary JSON (default data/glossary.json, else the example)")
    ap.add_argument("--engine", choices=["faster-whisper", "whisperx"])
    ap.add_argument("--model", help="whisper model: auto, tiny, base, small, medium, large-v3, ...")
    ap.add_argument("--language", help="auto or an ISO code like en")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--polish", choices=["none", "openai", "gguf"], help="LLM polish backend")
    ap.add_argument("--llm-url", help="OpenAI-compatible base URL (default http://localhost:11434/v1)")
    ap.add_argument("--llm-model", help="model name on that server (default qwen2.5:1.5b)")
    ap.add_argument("--max-chars", type=int, help="max characters per caption line (default 42)")
    ap.add_argument("--max-lines", type=int, help="max lines per caption (default 2)")
    ap.add_argument("--keep-fillers", "--no-verbatim", dest="keep_fillers", action="store_true",
                    help="keep fillers and stutters (skip the clean-up pass)")
    ap.add_argument("--vtt", action="store_true", help="also write a .vtt")
    ap.add_argument("--save-config", action="store_true", help="save the given options as the new defaults")
    return ap


def _apply_args(cfg: AppConfig, a) -> AppConfig:
    pairs = [("engine", a.engine), ("whisper_model", a.model), ("language", a.language), ("device", a.device),
             ("llm_backend", a.polish), ("llm_base_url", a.llm_url), ("llm_model", a.llm_model),
             ("max_chars_per_line", a.max_chars), ("max_lines", a.max_lines), ("glossary_path", a.glossary)]
    for key, val in pairs:
        if val is not None:
            setattr(cfg, key, val)
    if a.keep_fillers:
        cfg.clean_verbatim_enabled = False
    if a.vtt:
        cfg.export_vtt = True
    return cfg


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    a = _build_parser().parse_args(argv)
    try:
        cfg = _apply_args(AppConfig.load(a.config), a)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2

    if a.command == "doctor":
        from .doctor import run_doctor
        return run_doctor(cfg)
    if a.save_config:
        print(f"saved: {cfg.save(a.config)}")
        if not a.input:
            return 0
    if not a.input:
        print("ERROR: --input is required (or use: doctor, --save-config)")
        return 2

    from .core.pipeline import run_pipeline
    try:
        written = run_pipeline(a.input, cfg, stage=lambda s: print(f"== {s}", flush=True),
                               log=lambda m: print(m, flush=True), out_path=a.out)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return 1
    for w in written:
        print(f"OUTPUT: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
