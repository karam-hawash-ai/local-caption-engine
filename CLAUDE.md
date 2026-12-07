# Installing local-caption-engine (instructions for Claude Code)

You are setting up a local captioning engine for the user. Follow these steps in order.

Every command below calls the venv's Python as `$PY`. Set it once after step 2:

* macOS / Linux (bash, zsh): `PY=.venv/bin/python`
* Windows, Git Bash: `PY=.venv/Scripts/python.exe`
* Windows, PowerShell: `$PY = '.venv\Scripts\python.exe'` and call it as `& $PY ...`

## 1. Check prerequisites

- `python --version` (or `python3 --version`): 3.9 to 3.13. If missing, send the user to
  https://www.python.org/downloads/ and stop.
- `ffmpeg -version`: if missing, install it with the platform's package manager after asking the user
  (`winget install Gyan.FFmpeg`, `brew install ffmpeg`, `sudo apt install ffmpeg`), then open a new shell.
- `nvidia-smi` (optional): if it works, the machine has an NVIDIA GPU. Note it for step 4.
- Free disk: at least 1 GB for a CPU setup, 4 GB with the large-v3 model.
- Make sure you are in the kit folder (it has `caption_engine/` and `requirements.txt`). If the user gave a URL,
  ask where they want it, `git clone` it there and `cd` into the folder that holds `caption_engine/` (the repo
  root, or the kit's subfolder if it sits inside a larger repo). The folder must stay where it is afterwards.

## 2. Install

```
python -m venv .venv
$PY -m pip install -r requirements.txt -r requirements-dev.txt
```

## 3. Run the tests (no models needed)

```
$PY -m pytest -q
```

All 30 tests must pass. Fix any failure before going on.

## 4. Ask the user (one message)

1. **Glossary**: "Which product, tool, company or people names come up in your videos? Any words captions
   usually get wrong?" (Optional, but it is the biggest quality win.)
2. **GPU**: if `nvidia-smi` worked: "Use your NVIDIA GPU (fast, large-v3 model, needs ~3 GB download plus CUDA
   12 libraries) or stay on CPU (small model, slower)?" Otherwise tell them it will run on CPU.
3. **LLM polish**: "Do you run Ollama or another local LLM server? I can turn on the polish layer (off by
   default)."
4. **Line length**: 42 characters per line (standard) or narrower, e.g. 36 for vertical video?

## 5. Configure

- Copy `data/glossary.example.json` to `data/glossary.json` and replace its `terms` and `rules` with the user's
  answers. Rules only for clearly wrong forms (never ordinary English words). If they gave nothing, keep the
  example for a tech channel, or empty `terms` and `rules` if their topic is not technical (the example terms
  would bias Whisper towards developer words).
- GPU chosen: `$PY -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"` (~1.5 GB, Windows
  and Linux), then `doctor` must show `device=cuda`. If it still says the CUDA libraries are missing, tell the
  user and continue on CPU (everything works, only slower).
- Polish chosen with Ollama: confirm `ollama list` shows a model (suggest `ollama pull qwen2.5:1.5b`), then
  `--polish openai --llm-model <model>` in the save-config call below.
- Save the settings, for example:
  `$PY -m caption_engine --save-config --max-chars 42 [--polish openai --llm-model qwen2.5:1.5b]`
  Leave the device on `auto` (it uses the GPU whenever its libraries load and falls back to the CPU otherwise).
  Never save `--device cuda` unless `doctor` already shows `device=cuda`.

## 6. Smoke test

```
$PY -m caption_engine doctor        # must end with RESULT: ready
$PY scripts/smoke_e2e.py            # must end with SMOKE OK (downloads the 75 MB tiny model)
```

The smoke test synthesizes a neutral sentence with the system's own text-to-speech voice (Linux needs
`espeak-ng`; if it is missing and the user does not want it installed, skip the smoke test and say so). If the
user turned polish on, also run `scripts/smoke_e2e.py --polish openai --llm-model <model>`.

Warn the user that the **first real run downloads the full model** (large-v3 is about 3 GB on a GPU setup, small
about 480 MB on CPU) and can look idle for a few minutes.

## 7. Install the skill (ask first)

"Install the `local-captions` Claude Code skill so you can just ask me for captions?" If yes, run it **with the
venv Python** so the skill points at this environment:

```
$PY scripts/install_skill.py            # or --scope project --project-dir <folder>
```

The skill stores the absolute paths of this folder and its venv. If the kit is ever moved or the venv rebuilt,
re-run this command.

## 8. Report back

Tell the user: to **restart Claude Code** so the skill loads; where the engine lives, CPU or GPU, the model `auto` resolves to (from `doctor`), polish on or
off, the glossary path, the smoke test result, and how to use it: either ask Claude ("make captions for
<file>") or run `python -m caption_engine --input <file>` from the kit folder with the venv active.
