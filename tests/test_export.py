from caption_engine.core import export
from caption_engine.core.models import Cue


def test_timestamp_formatting():
    assert export.fmt_srt_ts(3661.5) == "01:01:01,500"
    assert export.fmt_vtt_ts(3661.5) == "01:01:01.500"
    assert export.fmt_srt_ts(0.0) == "00:00:00,000"
    assert export.fmt_srt_ts(-1.0) == "00:00:00,000"


def test_srt_write_and_roundtrip(tmp_path):
    cues = [
        Cue(1, 0.0, 1.5, ["Hello world"]),
        Cue(2, 2.0, 3.5, ["Line one", "Line two"]),
    ]
    p = tmp_path / "out.srt"
    export.write_srt(cues, p)
    parsed = export.parse_srt(p)
    assert len(parsed) == 2
    assert parsed[0]["index"] == 1
    assert abs(parsed[0]["start"] - 0.0) < 1e-3
    assert abs(parsed[1]["end"] - 3.5) < 1e-3
    assert parsed[1]["lines"] == ["Line one", "Line two"]


def test_vtt_has_header(tmp_path):
    p = tmp_path / "out.vtt"
    export.write_vtt([Cue(1, 0.0, 1.0, ["Hi"])], p)
    text = p.read_text(encoding="utf-8")
    assert text.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.000" in text


def test_unique_path(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text("x", encoding="utf-8")
    alt = export.unique_path(p)
    assert alt.name == "a (1).srt"
