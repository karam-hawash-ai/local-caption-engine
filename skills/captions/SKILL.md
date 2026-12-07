---
name: local-captions
description: Make clean, caption-ready SRT or VTT subtitles for a video or audio file entirely on this machine (local Whisper, glossary correction, optional local LLM polish), then review and fix the result. Use it whenever the user asks for captions, subtitles, an SRT/VTT, a transcript for a YouTube upload, or to fix misheard words in captions, even if they do not name this skill.
---

# Local captions

The engine lives at `{{ENGINE_DIR}}` and runs with `{{PYTHON}}` (the kit's virtual environment).
All commands below run from that folder. (In PowerShell, put `&` before the quoted Python path.)

## 1. Make the captions

```
{{PYTHON}} -m caption_engine --input "<video or audio file>" --out "<file>.srt"
```

Useful options: `--vtt` (also write WebVTT), `--max-chars 36` (narrower lines), `--language en` (skip
detection), `--model tiny|base|small|medium|large-v3` (accuracy vs speed; `auto` = large-v3 on an NVIDIA GPU,
small on CPU), `--polish openai` (use the local LLM server from the config), `--keep-fillers` (keep "um"s and
stutters instead of cleaning them).
Run `{{PYTHON}} -m caption_engine doctor` first if anything fails; it says what is missing.

Long files on a CPU are slow (with `small`, roughly the length of the video or more, depending on the CPU).
The first run of a model also downloads it (large-v3 is about 3 GB). Tell the user before starting a long run,
and run it in the background when the tool allows it.

## 2. Review the SRT before handing it over (always)

The engine is deliberately not verbatim: it removes fillers and stutters and fixes known terms. It is still
not psychic. Read the whole file and fix, in this order:

1. **Numbers and counts** ("fifteen" vs "fifty", version numbers, prices). Anything published later inherits
   them.
2. **Product, tool and command names** that are unknown to Whisper.
3. **Lost sentence casing** and capitals in the middle of a sentence.
Fix **only** mishearings, numbers, names and casing. Never reword, add or drop words the speaker actually said,
and never correct their grammar: captions must say exactly what was said (the engine already removed fillers).

**Never guess a correction.** Confirm it against something real: the video's on-screen text, the script or
notes the user gave you, the project's docs, or a second transcription pass with a bigger model
(`--model medium` or `large-v3`, written to a **different** `--out` such as `check.srt` so it does not
overwrite the file you are reviewing). If you cannot confirm it, leave it and list it for the user.

Fix each word **inside its own cue** so timings stay correct; re-wrap that cue's lines if needed (max two
lines, the configured line length). Never merge, split or re-time cues by hand.

## 3. Make recurring fixes permanent

When the same term will come up again (a product name, the user's name, a recurring tool), add it to
`{{ENGINE_DIR}}/data/glossary.json`:

* `terms`: the correct spelling (fed to Whisper as a hint and to the LLM polish).
* `rules`: `{"correct": "Kubernetes", "variants": ["cooper netties"]}`: exact mishearings to replace.

If `data/glossary.json` does not exist yet, copy `data/glossary.example.json` to it first; then back it up
before editing. Keep variants **tight**: a rule replaces the whole matched phrase, and a loose variant (an
ordinary English word) silently corrupts real speech. To confirm a new rule, re-run the file to a different
`--out` and compare; never overwrite the reviewed caption file.

## 4. Report

Tell the user where the caption file is, how many cues, which corrections you made (with the reason for
each), anything you could not confirm, and any glossary rules you added.
