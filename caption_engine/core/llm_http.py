"""Minimal client for any OpenAI-compatible chat endpoint running on your own machine
(Ollama, LM Studio, llama.cpp server, vLLM, ...). Standard library only.

It exposes the same ``create_chat_completion`` method as llama_cpp.Llama, so llm_polish works with
either backend unchanged.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def create_chat_completion(self, messages, temperature=0.1, top_p=0.9, max_tokens=1024,
                               response_format=None, **_):
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "top_p": top_p, "max_tokens": max_tokens, "stream": False}
        if response_format:
            payload["response_format"] = response_format
        return self._post("/chat/completions", payload)

    def ping(self) -> str:
        """Return '' if the server answers and knows the model, else a human-readable problem."""
        try:
            req = urllib.request.Request(self.base_url + "/models",
                                         headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            return f"no answer from {self.base_url} ({e}). Is the local LLM server running?"
        ids = [m.get("id", "") for m in (data.get("data") or [])]
        if ids and self.model not in ids:
            return (f"model '{self.model}' not found on {self.base_url}. Available: {', '.join(ids[:10])}. "
                    f"For Ollama: ollama pull {self.model}")
        return ""


def get_http_llm(cfg, log=None):
    llm = OpenAICompatibleLLM(cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key)
    problem = llm.ping()
    if problem:
        if log:
            log(f"[LLM][WARN] {problem} Skipping the polish pass (glossary-only output).")
        return None
    if log:
        log(f"[LLM] using {cfg.llm_model} at {cfg.llm_base_url}")
    return llm
