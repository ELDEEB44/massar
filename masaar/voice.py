from __future__ import annotations


import os
import tempfile


def stt_backend() -> str | None:
    try:
        import faster_whisper
        return f"faster-whisper ({os.getenv('MASAAR_WHISPER_MODEL', 'base.en')})"
    except Exception:
        return None


_model = None


def transcribe(audio_bytes: bytes) -> str | None:
    global _model
    if stt_backend() is None:
        return None
    from faster_whisper import WhisperModel

    if _model is None:
        _model = WhisperModel(os.getenv("MASAAR_WHISPER_MODEL", "base.en"), device="cpu", compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(audio_bytes)
        f.flush()
        segments, _ = _model.transcribe(f.name)
        return " ".join(s.text.strip() for s in segments).strip()
