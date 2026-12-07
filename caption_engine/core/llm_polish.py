"""Layer 3 — embedded LLM polish (local GGUF) with strict same-count contract and word-level
timestamp remapping.

The LLM fixes wrong words / technical terms / punctuation / casing ONLY. It must return the
same number of segments with the same ids; it never sees or sets a timestamp. Corrected text is
mapped back onto the ORIGINAL word-level timestamps via sequence alignment, so replaced spans
(e.g. "N 10 N" -> "n8n") inherit the original timing.
"""
from __future__ import annotations

import difflib
import json
import re

from .models import Segment, Word

_NRE = re.compile(r"[^\w']+", re.UNICODE)


def _n(t: str) -> str:
    return _NRE.sub("", t).lower()


_SYSTEM_TMPL = (
    "You are a subtitle correction engine. You fix transcription errors ONLY.\n"
    "Rules (ALL mandatory):\n"
    "- Return EXACTLY the same number of items, with the same ids, in the same order.\n"
    "- Correct misheard words, technical terms, punctuation, and capitalization.\n"
    "- Do NOT paraphrase, summarize, translate, add, remove, merge, or split text.\n"
    "- Keep the word count as close to the original as possible; change only what is wrong.\n"
    "- Preserve the speaker's exact wording and meaning.\n"
    "- These technical terms are correct (use this exact casing): {terms}.\n"
    'Output ONLY a JSON object: {{"items":[{{"id":<int>,"text":"<corrected>"}}, ...]}} and nothing else.'
)


# --- word-level timestamp remap (the core algorithm) -------------------------
def _spread(tokens: list[str], start: float, end: float) -> list[Word]:
    if not tokens:
        return []
    if len(tokens) == 1 or end <= start:
        return [Word(tokens[0] if len(tokens) == 1 else " ".join(tokens), start, max(end, start))]
    dur = (end - start) / len(tokens)
    return [Word(t, start + i * dur, start + (i + 1) * dur) for i, t in enumerate(tokens)]


def remap_words(orig_words: list[Word], corrected_text: str) -> list[Word]:
    new_tokens = corrected_text.split()
    if not new_tokens:
        return []
    if not orig_words:
        return [Word(t, 0.0, 0.0) for t in new_tokens]

    orig_norm = [_n(w.text) for w in orig_words]
    new_norm = [_n(t) for t in new_tokens]
    sm = difflib.SequenceMatcher(a=orig_norm, b=new_norm, autojunk=False)

    out: list[Word] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for oi, nj in zip(range(i1, i2), range(j1, j2)):
                w = orig_words[oi]
                out.append(Word(new_tokens[nj], w.start, w.end, w.score))
        elif tag == "replace":
            span_start = orig_words[i1].start
            span_end = orig_words[i2 - 1].end
            if span_end < span_start:
                span_end = span_start
            n_new = j2 - j1
            if n_new == 1:
                out.append(Word(new_tokens[j1], span_start, span_end))
            elif n_new > 1:
                dur = (span_end - span_start) / n_new
                for k, nj in enumerate(range(j1, j2)):
                    out.append(Word(new_tokens[nj], span_start + k * dur,
                                    span_start + (k + 1) * dur))
            # n_new == 0 means a pure deletion of original tokens → drop them
        elif tag == "delete":
            continue
        elif tag == "insert":
            if out:
                anchor = out[-1].end
            elif i1 < len(orig_words):
                anchor = orig_words[i1].start
            else:
                anchor = orig_words[-1].end
            for nj in range(j1, j2):
                out.append(Word(new_tokens[nj], anchor, anchor))

    if not out:
        return _spread(new_tokens, orig_words[0].start, orig_words[-1].end)
    return out


# --- LLM call + parsing ------------------------------------------------------
def _messages(items: list[dict], terms: list[str], strict: bool = False) -> list[dict]:
    system = _SYSTEM_TMPL.format(terms=", ".join(terms))
    if strict:
        system += ("\nCRITICAL: Output every id exactly once, same count as input. "
                   "Return ONLY the JSON object, no prose, no code fences.")
    payload = json.dumps({"items": items}, ensure_ascii=False)
    user = ("Correct the following subtitle segments. Return JSON with the same ids and count.\n"
            + payload)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _max_tokens(items: list[dict], n_ctx: int) -> int:
    approx_chars = sum(len(it.get("text", "")) for it in items)
    want = approx_chars // 2 + 512   # generous headroom for JSON structure
    return max(256, min(want, max(512, n_ctx // 2)))


def _complete(llm, messages, max_tokens: int) -> str:
    try:
        resp = llm.create_chat_completion(
            messages=messages,
            temperature=0.1,
            top_p=0.9,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return resp["choices"][0]["message"]["content"] or ""
    except Exception:
        # retry without the JSON grammar in case a build/model rejects response_format
        try:
            resp = llm.create_chat_completion(
                messages=messages, temperature=0.1, top_p=0.9, max_tokens=max_tokens)
            return resp["choices"][0]["message"]["content"] or ""
        except Exception:
            return ""


def _parse_items(text: str) -> dict[int, str] | None:
    if not text:
        return None
    data = None
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
    if data is None:
        return None
    items = data.get("items") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    if not isinstance(items, list):
        return None
    out: dict[int, str] = {}
    for it in items:
        if not isinstance(it, dict) or "id" not in it:
            continue
        try:
            gid = int(it["id"])
        except Exception:
            continue
        txt = it.get("text")
        if isinstance(txt, str):
            out[gid] = txt.strip()
    return out


def _is_degenerate(corrected: str, original: str) -> bool:
    c = corrected.strip()
    if not c:
        return True
    base = len(original.strip()) or 1
    ratio = len(c) / base
    return ratio < 0.5 or ratio > 2.0


def _polish_batch(llm, items: list[dict], terms: list[str], n_ctx: int) -> dict[int, str]:
    ids_sent = {it["id"] for it in items}
    mt = _max_tokens(items, n_ctx)
    parsed = _parse_items(_complete(llm, _messages(items, terms), mt)) or {}
    if not ids_sent.issubset(parsed.keys()):
        retry = _parse_items(_complete(llm, _messages(items, terms, strict=True), mt))
        if retry:
            parsed = {**parsed, **retry}
    return parsed


# --- public entry point ------------------------------------------------------
def polish(llm, segments: list[Segment], terms: list[str], cfg,
           log=None, should_cancel=None, progress=None) -> list[Segment]:
    if llm is None:
        if log:
            log("[LLM] polish skipped (model unavailable) — glossary-only output.")
        return segments

    n_ctx = int(getattr(cfg, "gguf_n_ctx", 8192))
    batch_size = max(1, int(getattr(cfg, "llm_batch_segments", 20)))
    indexed = list(enumerate(segments))
    total = len(indexed)
    done = 0

    for b0 in range(0, total, batch_size):
        if should_cancel and should_cancel():
            if log:
                log("[LLM] cancelled.")
            break
        batch = indexed[b0:b0 + batch_size]
        items = [{"id": gid, "text": seg.text} for gid, seg in batch]
        corrected = _polish_batch(llm, items, terms, n_ctx)

        for gid, seg in batch:
            new_text = corrected.get(gid)
            if new_text is None or _is_degenerate(new_text, seg.text):
                continue  # per-segment fallback: keep original words + timestamps
            seg.words = remap_words(seg.words, new_text)
            seg.recompute_bounds()

        done = min(b0 + batch_size, total)
        if progress:
            progress(done, total)
        if log:
            log(f"[LLM] polished {done}/{total} segments")
    return segments
