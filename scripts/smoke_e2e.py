#!/usr/bin/env python3
"""Real end-to-end smoke test: synthesize a neutral sample, transcribe it with a SMALL Whisper model on
the CPU, and check the caption file. Downloads the model once (~75 MB for tiny) into models/.

    python scripts/smoke_e2e.py              # tiny model, CPU, no LLM polish
    python scripts/smoke_e2e.py --model base
    python scripts/smoke_e2e.py --polish openai --llm-model qwen2.5:1.5b   # also exercise your polish server

Exit 0 = the pipeline produced a valid SRT that contains the expected words.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
EXPECT = ["GitHub", "SQL", "JSON", "ffmpeg"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--polish", default="none")
    ap.add_argument("--llm-model")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "sample.wav"
        srt = Path(td) / "sample.srt"
        r = subprocess.run([sys.executable, str(KIT / "scripts" / "make_sample_audio.py"), str(wav)])
        if r.returncode != 0:
            print("SMOKE FAIL: could not synthesize the sample audio")
            return 1
        cmd = [sys.executable, "-m", "caption_engine", "--input", str(wav), "--out", str(srt),
               "--model", a.model, "--device", a.device, "--polish", a.polish]
        if a.llm_model:
            cmd += ["--llm-model", a.llm_model]
        r = subprocess.run(cmd, cwd=KIT)
        if r.returncode != 0 or not srt.exists():
            print("SMOKE FAIL: the pipeline did not write a caption file")
            return 1
        sys.path.insert(0, str(KIT))
        from caption_engine.core.export import parse_srt
        cues = parse_srt(srt)
        text = " ".join(" ".join(c["lines"]) for c in cues)
        print("\n--- caption file ---")
        print(srt.read_text(encoding="utf-8-sig"))
        found = [w for w in EXPECT if w.lower() in text.lower()]
        ordered = all(a["start"] < a["end"] <= b["start"] for a, b in zip(cues, cues[1:]))
        print(f"cues: {len(cues)}, expected terms found: {found}, timing ordered: {ordered}")
        if not cues or not ordered or len(found) < 2:
            print("SMOKE FAIL: caption file is empty, out of order, or missed most expected terms")
            return 1
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
