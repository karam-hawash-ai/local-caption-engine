# local-caption-engine

**Give this repo's URL to Claude Code and say: set this up for me.**

Turn any video or audio file into clean, upload-ready captions (SRT or VTT) **entirely on your own machine**:
no cloud API, no per-minute fees, nothing uploaded. Plus a Claude Code skill that runs it and **reviews the
captions** before you publish them.

Plain Whisper output is not caption-ready: it mishears your product names ("git hub", "cooper netties"),
keeps every "um" and "the the", and dumps long lines that flash by too fast to read. This engine fixes that in
three correction layers and then packs proper captions:

1. **Biasing**: your glossary terms are given to Whisper as a hint, so it hears them right more often.
2. **Glossary rules**: known mishearings are replaced deterministically (`"n 8 n"` becomes `n8n`), keeping each
   word's timestamp.
3. **Optional local LLM polish**: a small local model (Ollama, LM Studio, llama.cpp) fixes the remaining wrong
   words, punctuation and casing under a strict contract: same segments, same ids, no paraphrasing, and the
   corrected words are mapped back onto the original word timings.

Then it removes fillers and stutters (conservatively: "so" and "you know" stay), and packs cues to caption
standards: at most 2 lines of 42 characters (configurable), a reading speed of at most 17 characters per
second, 1 to 6 seconds per cue, never splitting a word.

## Example

```
$ python -m caption_engine --input talk.mp4
== Extracting audio
== Transcribing
[ENV] engine=faster-whisper model=large-v3 device=cuda compute_type=float16
== Correcting and packing captions
OUTPUT: talk.srt

$ cat talk.srt
1
00:00:00,000 --> 00:00:01,941
Today we push the code to GitHub.

2
00:00:02,880 --> 00:00:06,820
Then we query the database with SQL and
export the results as JSON.
```

In Claude Code, after setup: *"make captions for ~/Videos/talk.mp4"*. Claude runs the engine, reads the SRT,
fixes numbers and names it can confirm, and adds recurring fixes to your glossary.

## Requirements

- Python 3.9 to 3.13 and **ffmpeg** on your PATH.
- Disk: about 350 MB for the Python packages (measured on Windows), plus the Whisper model you choose (tiny 75 MB,
  small 480 MB, large-v3 3 GB), downloaded once into `models/` on its first use.
- Optional NVIDIA GPU (CUDA 12): makes large-v3 practical for long videos. Without one, the CPU runs the
  `small` model; expect roughly the length of the video or more, depending on the CPU.
- Optional local LLM server for the polish layer (for example Ollama with `qwen2.5:1.5b`, ~1 GB).
- Tested on Windows 11 (CPU and NVIDIA GPU). macOS and Linux run the same Python code but have not been tested
  yet; faster-whisper uses the CPU on macOS (Apple GPUs are not supported by it).

## What you will be asked

Nothing secret. Only:

1. Where to keep the kit (the folder stays put; the skill points at it).
2. GPU or CPU (detected automatically; you confirm).
3. **Your glossary**: the product, tool and people names that appear in your videos, and any mishearings you
   already know about.
4. Whether to turn on the **LLM polish** (needs Ollama or another local server; off by default).
5. Caption line length (42 characters is standard; 32 to 36 suits vertical video).

## Manual setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                        # 30 tests, no models needed
python -m caption_engine doctor            # checks ffmpeg, faster-whisper, GPU, glossary, LLM
python scripts/smoke_e2e.py                # real run on a synthetic voice with the tiny model
cp data/glossary.example.json data/glossary.json   # PowerShell: Copy-Item ...; then edit it
python -m caption_engine --input your-video.mp4
python scripts/install_skill.py            # optional: the Claude Code skill `local-captions` (from skills/captions)
```

Re-run `install_skill.py` if you ever move the kit folder or rebuild the venv: the skill stores both paths.

NVIDIA GPU: faster-whisper also needs the CUDA 12 cuBLAS and cuDNN 9 libraries. The simplest way, on Windows
and Linux: `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"` inside the venv (~1.5 GB); the engine finds
them on its own. Without them, `auto` quietly uses the CPU and `doctor` tells you why.

LLM polish with Ollama: install Ollama, `ollama pull qwen2.5:1.5b`, then
`python -m caption_engine --save-config --polish openai --llm-model qwen2.5:1.5b`. Any OpenAI-compatible local
server works (`--llm-url http://localhost:1234/v1` for LM Studio). Alternatively `pip install -r
requirements-gguf.txt` and `--polish gguf` runs an embedded model (downloads ~1.3 GB from Hugging Face).

Tighter word timing: `requirements-whisperx.txt` and `--engine whisperx` add wav2vec2 forced alignment (needs
PyTorch; see that file).

## Configuration

`python -m caption_engine --save-config <options>` writes `data/config.json`. Main keys: `engine`,
`whisper_model` (`auto` = large-v3 on GPU, small on CPU), `language`, `device`, `llm_backend`
(`none`/`openai`/`gguf`), `llm_base_url`, `llm_model`, `max_chars_per_line`, `max_lines`, `max_cps`,
`clean_verbatim_enabled`, `fillers`, `export_vtt`, `output_dir`. Environment variables are in `.env.example`.

**The glossary** (`data/glossary.json`): `terms` are correct spellings; `rules` map exact mishearings to them.
Keep variants tight: a rule replaces the whole matched phrase, so never use an ordinary English word as a
variant.

## Troubleshooting

- **`ffmpeg not found`**: install it (`winget install Gyan.FFmpeg`, `brew install ffmpeg`,
  `sudo apt install ffmpeg`) and open a new terminal.
- **GPU not used**: `doctor` says "CUDA libraries are missing"; install the two pip packages above inside the
  venv. `--device cuda` fails loudly instead of falling back, which is useful to check the GPU setup.
- **Very slow**: you are on CPU with a big model. Use `--model small` (or `base`), or a GPU.
- **A term keeps coming out wrong**: add it to `terms`, and the exact mishearing to `rules`.
- **LLM polish skipped**: `doctor` says why (server not running, model not pulled). Captions are still written
  without it.
- **Hugging Face download is slow or blocked**: models download from huggingface.co on first use. Set
  `CAPTION_ENGINE_MODELS` to a folder with more space, or copy an existing faster-whisper model there.
- **Captions are not word-for-word**: by design (fillers and stutters are removed). Use `--keep-fillers` to keep
  them.

## License

MIT (see `LICENSE`). Models are downloaded from their own publishers under their own licenses: Whisper and
faster-whisper (MIT), Qwen2.5 1.5B/7B/14B (Apache 2.0).
