"""
Word-timing-only speech recognition on the isolated vocal track.

This exists to answer "where in the song does a new sung word start",
as a beat position - NOT "what are the words". The recognized text
itself is read out of Whisper's result and discarded within
word_start_times() below; it is never returned, logged, or stored
anywhere, because the actual lyrics are copyrighted and this backend
has no license to redistribute them. Only the timing is a fact about
the audio itself.

Uses Whisper (optional dependency, same pattern as Demucs in
separation.py - heavy, pulls in its own model weights on first use,
not required for local dev/test without it).
"""

import logging

logger = logging.getLogger(__name__)

_whisper_available: bool | None = None
_model = None

WHISPER_MODEL_SIZE = "small"


def _check_whisper() -> bool:
    global _whisper_available
    if _whisper_available is None:
        try:
            import whisper  # noqa: F401
            _whisper_available = True
        except ImportError:
            _whisper_available = False
            logger.warning(
                "openai-whisper not installed - word-start-time "
                "transcription is unavailable (see requirements.txt)."
            )
    return _whisper_available


def _get_model():
    global _model
    if _model is None:
        import whisper
        _model = whisper.load_model(WHISPER_MODEL_SIZE)
    return _model


def word_start_times(wav_path: str, language: str = "ta") -> list[float]:
    """Returns the start time (seconds) of every recognized word in the
    clip. The words themselves are never kept - only `word["start"]` is
    read off each entry before the recognition result goes out of scope."""
    if not _check_whisper():
        return []

    model = _get_model()
    result = model.transcribe(wav_path, language=language, word_timestamps=True)

    starts: list[float] = []
    for segment in result.get("segments", []):
        for word in segment.get("words", []):
            starts.append(float(word["start"]))
    return starts
