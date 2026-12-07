#!/usr/bin/env python3
"""Make a short neutral speech sample with the operating system's own text-to-speech voice, so the
smoke test never needs anyone's real voice and the repo ships no audio.

    python scripts/make_sample_audio.py out/sample.wav

Windows: System.Speech (built in). macOS: `say` (built in). Linux: `espeak-ng` or `espeak`
(apt install espeak-ng). The result is converted to 16 kHz mono WAV with ffmpeg when available.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEXT = ("Today we push the code to GitHub. Then we query the database with SQL "
        "and export the results as JSON. Finally, the video gets rendered with ffmpeg in one go.")


def _ffmpeg_to_16k(src: Path, dst: Path) -> None:
    ff = shutil.which("ffmpeg")
    if not ff:
        if src != dst:
            shutil.copyfile(src, dst)
        return
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                    "-acodec", "pcm_s16le", str(dst)], check=True)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw"
        if os.name == "nt":
            raw = raw.with_suffix(".wav")
            ps = ("Add-Type -AssemblyName System.Speech; "
                  "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.SetOutputToWaveFile('{raw}'); $s.Rate = 0; $s.Speak($env:SAMPLE_TEXT); $s.Dispose()")
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                           env={**os.environ, "SAMPLE_TEXT": TEXT})
        elif sys.platform == "darwin":
            raw = raw.with_suffix(".aiff")
            subprocess.run(["say", "-o", str(raw), TEXT], check=True)
        else:
            tts = shutil.which("espeak-ng") or shutil.which("espeak")
            if not tts:
                print("No text-to-speech found. Install one: sudo apt install espeak-ng")
                return 1
            raw = raw.with_suffix(".wav")
            subprocess.run([tts, "-w", str(raw), TEXT], check=True)
        _ffmpeg_to_16k(raw, out)
    print(f"wrote {out}")
    print(f"expected words: {TEXT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
