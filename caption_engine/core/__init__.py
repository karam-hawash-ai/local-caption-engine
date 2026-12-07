"""Pure-logic pipeline core. Heavy ML deps (faster-whisper / whisperx / llama_cpp) are imported
lazily inside the functions that need them, so importing e.g. ``segment`` or ``export`` stays cheap.
"""
