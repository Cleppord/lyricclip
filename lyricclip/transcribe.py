"""Lyrics transcription with faster-whisper (runs locally, no API key)."""
from __future__ import annotations

from pathlib import Path

from .lyrics import Word

# Errors that mean "there's a GPU, but NVIDIA's CUDA libraries aren't installed/usable"
_GPU_ERRORS = ("cublas", "cudnn", "cuda", "libcudart", "nvrtc")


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
    try:
        model = WhisperModel(model_size, device=device, compute_type="default")
        words, info = _run(model, audio, language, vad)
    except (RuntimeError, ValueError, OSError) as e:
        if device == "cpu" or not any(k in str(e).lower() for k in _GPU_ERRORS):
            raise
        # NVIDIA GPU found but CUDA isn't set up — CPU works everywhere, just slower.
        progress("GPU libraries not available — transcribing on the CPU instead…")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        words, info = _run(model, audio, language, vad)

    progress(f"Got {len(words)} words (language: {info.language}).")
    return words
