"""Lyrics transcription with faster-whisper (runs locally, no API key)."""
from __future__ import annotations

from pathlib import Path

from .lyrics import Word

# Errors that mean "there's a GPU, but NVIDIA's CUDA libraries aren't installed/usable"
_GPU_ERRORS = ("cublas", "cudnn", "cuda", "libcudart", "nvrtc")


def _expose_pip_cuda_libs():
    """Let ctranslate2 find CUDA DLLs installed with `pip install .[gpu]`.

    The nvidia-cublas-cu12 / nvidia-cudnn-cu12 wheels put their DLLs in
    site-packages/nvidia/<lib>/bin, which Windows doesn't search on its own.
    """
    import os
    import sys
    dirs = []
    for base in map(Path, sys.path):
        nv = base / "nvidia"
        if nv.is_dir():
            dirs += [d for d in nv.glob("*/bin") if d.is_dir()]   # Windows
            dirs += [d for d in nv.glob("*/lib") if d.is_dir()]   # Linux
    for d in dirs:
        if str(d) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass
    return dirs


def _run(model, audio, language, vad):
    segments, info = model.transcribe(
        audio,
        language=language or None,
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=False,  # stops repeated-chorus hallucination loops
        vad_filter=vad,
    )
    words: list[Word] = []
    for seg in segments:  # segments is lazy: the real work (and GPU errors) happen here
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append(Word(text, float(w.start), float(w.end)))
    return words, info


def transcribe_words(audio_path: str | Path, model_size: str = "small",
                     language: str | None = None, device: str = "auto",
                     vad: bool = False, progress=print) -> list[Word]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "Transcription needs faster-whisper:  pip install faster-whisper") from e

    # Decode with ffmpeg ourselves (16 kHz mono, what Whisper expects) instead of letting
    # faster-whisper use PyAV, whose API changes between versions and breaks decoding.
    from .audio import load_mono
    audio = load_mono(audio_path, sr=16000)

    progress(f"Loading Whisper model '{model_size}' (first run downloads it)…")
    progress("Transcribing… (sung vocals are harder than speech — a vocal stem helps a lot)")
    _expose_pip_cuda_libs()
    try:
        import ctranslate2
        gpus = ctranslate2.get_cuda_device_count()
    except Exception:
        gpus = 0
    if device == "auto":
        device = "cuda" if gpus else "cpu"
    progress(f"Using the {'GPU' if device == 'cuda' else 'CPU'}.")
    try:
        model = WhisperModel(model_size, device=device,
                             compute_type="float16" if device == "cuda" else "int8")
        words, info = _run(model, audio, language, vad)
    except (RuntimeError, ValueError, OSError) as e:
        if device == "cpu" or not any(k in str(e).lower() for k in _GPU_ERRORS):
            raise
        # NVIDIA GPU found but CUDA isn't set up — CPU works everywhere, just slower.
        progress(f"GPU libraries not available ({e}) — transcribing on the CPU instead…")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        words, info = _run(model, audio, language, vad)

    progress(f"Got {len(words)} words (language: {info.language}).")
    return words
