"""The OpenAI-compatible polish client against a stub server on localhost (stands in for Ollama /
LM Studio / llama.cpp server). No real model, no network beyond 127.0.0.1."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from caption_engine.config import AppConfig
from caption_engine.core.llm_http import OpenAICompatibleLLM, get_http_llm
from caption_engine.core.models import Segment, Word
from caption_engine.core.pipeline import postprocess


class _Stub(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "stub-model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        items = json.loads(req["messages"][-1]["content"].split("\n", 1)[1])["items"]
        fixed = [{"id": it["id"], "text": it["text"].replace("cloud", "Claude")} for it in items]
        self._send({"choices": [{"message": {"content": json.dumps({"items": fixed})}}]})


def _server():
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_polish_through_openai_compatible_server():
    srv = _server()
    try:
        cfg = AppConfig(llm_backend="openai", llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                        llm_model="stub-model")
        llm = get_http_llm(cfg)
        assert llm is not None
        words = [Word(t, i * 0.4, i * 0.4 + 0.3) for i, t in enumerate("we asked cloud to write the test".split())]
        seg = Segment(0, 0, "", words)
        seg.recompute_bounds()
        cues = postprocess([seg], cfg, {"terms": [], "rules": []}, llm)
        text = " ".join(" ".join(c.lines) for c in cues)
        assert "Claude" in text and "cloud" not in text
        assert abs(cues[0].start - 0.0) < 1e-6          # original word timing kept
    finally:
        srv.shutdown()


def test_unknown_model_and_dead_server_skip_polish():
    srv = _server()
    try:
        problem = OpenAICompatibleLLM(f"http://127.0.0.1:{srv.server_port}/v1", "missing").ping()
        assert "not found" in problem
    finally:
        srv.shutdown()
    cfg = AppConfig(llm_backend="openai", llm_base_url="http://127.0.0.1:9/v1", llm_model="x")
    assert get_http_llm(cfg) is None                    # polish skipped, captions still written
