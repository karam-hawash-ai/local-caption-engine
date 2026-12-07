"""Offline end-to-end test of everything after speech recognition: glossary rules, LLM polish (with a
fake model), filler/stutter removal, caption packing and SRT export. No models, GPU or ffmpeg needed."""
import json
import os
import subprocess
import sys
from pathlib import Path

from caption_engine.config import AppConfig
from caption_engine.core import export
from caption_engine.core.glossary import load_glossary
from caption_engine.core.models import Segment, Word
from caption_engine.core.pipeline import postprocess

KIT = Path(__file__).resolve().parent.parent
EXAMPLE_GLOSSARY = KIT / "data" / "glossary.example.json"


def _segment(text, t0=0.0, step=0.35):
    words = [Word(tok, t0 + i * step, t0 + i * step + 0.3) for i, tok in enumerate(text.split())]
    s = Segment(0, 0, "", words)
    s.recompute_bounds()
    return s


def _asr_output():
    # What a raw Whisper pass typically returns: mishearings, fillers, a stutter.
    return [
        _segment("So um today we push the the code to git hub.", 0.0),
        _segment("Then we query the database with s q l and uh export JSON.", 5.0),
        _segment("Finally the video gets rendered with f f mpeg in one go.", 10.0),
    ]


class FakeLLM:
    """Stands in for Ollama / llama.cpp: fixes one word, keeps the JSON contract."""

    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, messages, **_):
        self.calls += 1
        items = json.loads(messages[-1]["content"].split("\n", 1)[1])["items"]
        out = [{"id": it["id"], "text": it["text"].replace("Finally the video", "Finally, the video")} for it in items]
        return {"choices": [{"message": {"content": json.dumps({"items": out})}}]}


def test_layers_two_and_three_and_packing(tmp_path):
    cfg = AppConfig()
    glossary = load_glossary(EXAMPLE_GLOSSARY)
    llm = FakeLLM()
    cues = postprocess(_asr_output(), cfg, glossary, llm)
    text = " ".join(" ".join(c.lines) for c in cues)
    assert "GitHub" in text and "git hub" not in text          # layer 2
    assert "SQL" in text and "s q l" not in text
    assert "ffmpeg" in text
    assert "Finally, the video" in text                        # layer 3 (fake model)
    assert llm.calls >= 1
    assert " um " not in f" {text} " and " uh " not in f" {text} "   # fillers gone
    assert "the the" not in text                                # stutter collapsed
    for c in cues:                                             # packing constraints
        assert len(c.lines) <= cfg.max_lines
        assert all(len(ln) <= cfg.max_chars_per_line for ln in c.lines)
        assert c.end > c.start
    for a, b in zip(cues, cues[1:]):
        assert b.start >= a.end

    out = export.write_srt(cues, tmp_path / "out.srt")
    parsed = export.parse_srt(out)
    assert [c["index"] for c in parsed] == list(range(1, len(cues) + 1))
    assert parsed[0]["start"] >= 0.0


def test_no_llm_still_corrects_with_glossary():
    cues = postprocess(_asr_output(), AppConfig(), load_glossary(EXAMPLE_GLOSSARY), llm=None)
    text = " ".join(" ".join(c.lines) for c in cues)
    assert "GitHub" in text and "Finally the video" in text


def test_narrow_lines_option():
    cfg = AppConfig(max_chars_per_line=20)
    cues = postprocess(_asr_output(), cfg, load_glossary(EXAMPLE_GLOSSARY))
    assert all(len(ln) <= 20 for c in cues for ln in c.lines)


def test_cli_doctor_and_save_config(tmp_path):
    env = {**os.environ, "CAPTION_ENGINE_CONFIG": str(tmp_path / "config.json"),
           "CAPTION_ENGINE_MODELS": str(tmp_path / "models")}
    r = subprocess.run([sys.executable, "-m", "caption_engine", "--save-config", "--max-chars", "36"],
                       cwd=KIT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads((tmp_path / "config.json").read_text())["max_chars_per_line"] == 36
    r = subprocess.run([sys.executable, "-m", "caption_engine", "doctor"], cwd=KIT, env=env,
                       capture_output=True, text=True)
    assert "RESULT:" in r.stdout, r.stdout + r.stderr
    r = subprocess.run([sys.executable, "-m", "caption_engine"], cwd=KIT, env=env, capture_output=True, text=True)
    assert r.returncode == 2
