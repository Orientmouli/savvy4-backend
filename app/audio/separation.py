"""
Melody/vocal isolation - the single biggest fix over SAVVY3, which ran
pitch tracking on the full mix.

Uses Demucs (2-stem vocals/no_vocals mode) when it's installed. Demucs
pulls in PyTorch and is heavy, so it's an optional dependency: local dev
can run the rest of the pipeline against a synthetic/already-monophonic
clip without it (see tests/test_pipeline_synthetic.py). On the deployed
backend it MUST be installed (it's in requirements.txt) - without it,
results on a real polyphonic cinema-song mix degrade towards SAVVY3's
original quality, because there's no other separation stage.

Each chunk of audio is separated in its own short-lived subprocess (see
separate_chunk_worker.py) rather than in-process. Demucs/PyTorch's CPU
memory does not fully release between repeated in-process calls - this
server's memory graph showed a jagged step-wise climb across chunks that
never returned to baseline, eventually crossing the 2GB limit on a real
3+ minute capture even with small, correctly-bounded chunks. A fresh
process per chunk means the OS fully reclaims everything when it exits,
so nothing accumulates across a long clip's worth of chunks.
"""

import logging
import os
import subprocess
import sys
import tempfile

import numpy as np

logger = logging.getLogger(__name__)

_demucs_available: bool | None = None

CHUNK_SECONDS = 20
DEMUCS_NATIVE_SAMPLERATE = 44100  # htdemucs's fixed native rate
WORKER_TIMEOUT_SECONDS = 120  # generous: model load + inference for one chunk


def _check_demucs() -> bool:
    global _demucs_available
    if _demucs_available is None:
        try:
            import demucs.api  # noqa: F401
            _demucs_available = True
        except ImportError:
            _demucs_available = False
            logger.warning(
                "demucs not installed - falling back to a crude mid-band "
                "filter for melody isolation. Install demucs for real "
                "results on polyphonic mixes (see requirements.txt)."
            )
    return _demucs_available


def _separate_chunk_subprocess(chunk: np.ndarray, samplerate: int) -> np.ndarray:
    import soundfile as sf

    fd_in, in_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd_in)
    out_path = in_path + ".out.wav"
    try:
        sf.write(in_path, chunk, samplerate)
        result = subprocess.run(
            [sys.executable, "-m", "app.audio.separate_chunk_worker", in_path, out_path],
            capture_output=True,
            timeout=WORKER_TIMEOUT_SECONDS,
        )
        if result.returncode != 0 or not os.path.exists(out_path):
            logger.error(
                "separate_chunk_worker failed (returncode=%s): %s",
                result.returncode, result.stderr.decode(errors="replace")[-2000:],
            )
            raise RuntimeError("Melody separation subprocess failed for one chunk")
        melody_chunk, _ = sf.read(out_path, dtype="float32")
        return melody_chunk
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)


def isolate_melody(y: np.ndarray, sr: int) -> tuple[np.ndarray, int, bool]:
    """Returns (mono_signal, sample_rate, used_demucs) of the isolated
    lead vocal/melody line, or a best-effort fallback if Demucs isn't
    available. used_demucs lets the caller warn the client when results
    come from the crude fallback instead of real separation - previously
    that distinction only reached a server-side log line, so a client
    had no way to know why a real polyphonic song came out noisy."""
    if _check_demucs():
        import librosa

        samplerate = DEMUCS_NATIVE_SAMPLERATE
        # Demucs does NOT resample internally despite what its docs
        # suggest - audio at any other rate gets silently treated as if
        # it already were at the model's native rate, corrupting pitch
        # and tempo. Resample ourselves first.
        y_native = librosa.resample(y, orig_sr=sr, target_sr=samplerate) if sr != samplerate else y

        chunk_len = int(CHUNK_SECONDS * samplerate)
        melody_chunks: list[np.ndarray] = []

        for start in range(0, len(y_native), chunk_len):
            chunk = y_native[start:start + chunk_len]
            if len(chunk) == 0:
                continue
            melody_chunks.append(_separate_chunk_subprocess(chunk, samplerate))

        melody = np.concatenate(melody_chunks) if melody_chunks else np.zeros(0, dtype=np.float32)
        return melody, samplerate, True

    return _fallback_filter(y, sr), sr, False


def _fallback_filter(y: np.ndarray, sr: int) -> np.ndarray:
    """Crude band-pass around the typical lead vocal/melody range
    (roughly 150Hz-1.2kHz), purely so local dev without Demucs still
    produces a plausible-looking pipeline run. Not a substitute for real
    source separation."""
    from scipy.signal import butter, sosfilt

    sos = butter(4, [150, 1200], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, y)
