"""ffmpeg detection + 16 kHz mono PCM WAV extraction."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


class FfmpegMissingError(RuntimeError):
    pass


class AudioExtractionError(RuntimeError):
    pass


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def has_ffmpeg() -> bool:
    return find_ffmpeg() is not None


def probe_duration(path: str | Path) -> float | None:
    fp = find_ffprobe()
    if not fp:
        return None
    try:
        out = subprocess.run(
            [fp, "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True, text=True, creationflags=_no_window(),
        )
        data = json.loads(out.stdout or "{}")
        dur = float(data.get("format", {}).get("duration", 0.0))
        return dur or None
    except Exception:
        return None


def is_wav_16k_mono(path: str | Path) -> bool:
    p = Path(path)
    if p.suffix.lower() != ".wav":
        return False
    fp = find_ffprobe()
    if not fp:
        return False
    try:
        out = subprocess.run(
            [fp, "-v", "quiet", "-print_format", "json", "-show_streams",
             "-select_streams", "a:0", str(path)],
            capture_output=True, text=True, creationflags=_no_window(),
        )
        streams = json.loads(out.stdout or "{}").get("streams") or [{}]
        st = streams[0]
        return (str(st.get("sample_rate")) == "16000"
                and int(st.get("channels", 0)) == 1
                and str(st.get("codec_name", "")).startswith("pcm_s16"))
    except Exception:
        return False


def extract_wav(src: str | Path, out_path: str | Path, log=None) -> str:
    """Extract a 16 kHz mono signed-16-bit PCM WAV from any audio/video file."""
    ff = find_ffmpeg()
    if not ff:
        raise FfmpegMissingError("ffmpeg not found on PATH")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-y", "-i", str(src), "-vn", "-acodec", "pcm_s16le",
           "-ar", "16000", "-ac", "1", str(out_path)]
    if log:
        log("ffmpeg: " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=_no_window())
    if proc.returncode != 0 or not out_path.exists():
        tail = (proc.stderr or "")[-1200:]
        low = tail.lower()
        if ("does not contain any stream" in low or "no audio" in low
                or "invalid data found" in low or "could not find codec" in low):
            raise AudioExtractionError(
                "No usable audio track found (or the file is corrupt).\n\n" + tail)
        raise AudioExtractionError("ffmpeg failed to extract audio:\n\n" + tail)
    return str(out_path)
