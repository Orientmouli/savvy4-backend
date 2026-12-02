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
"""

import gc
import logging

import numpy as np

logger = logging.getLogger(__name__)

_demucs_available: bool | None = None

# Demucs's own segment= parameter was not enough by itself to bound this
# server's memory use on a real ~90-150s capture (still OOM'd a 2GB
# instance twice, even with segment=10 set). Chunking the audio ourselves
# BEFORE it ever reaches Demucs, one bounded piece at a time with an
# explicit gc.collect() between pieces, is the version of this that's
# actually guaranteed not to scale with total clip length regardless of
# whether Demucs's own internal segment handling is doing anything.
# htdemucs's native training segment is ~7.8s - staying at/under that is
# also the most model-appropriate chunk size, not just the safest one.
CHUNK_SECONDS = 8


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


def isolate_melody(y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Returns (mono_signal, sample_rate) of the isolated lead
    vocal/melody line, or a best-effort fallback if Demucs isn't
    available."""
    if _check_demucs():
        import torch
        from demucs.api import Separator

        torch.set_num_threads(1)  # predictable, lower peak memory over parallelism
        separator = Separator(model="htdemucs", segment=8, jobs=0, shifts=1)
        samplerate = separator.samplerate

        chunk_len = int(CHUNK_SECONDS * sr)
        original_len = len(y)
        # htdemucs's forward pass reshapes its input assuming an exact
        # multiple of the segment length in samples - a short/irregular
        # last chunk (or a clip shorter than one chunk, like the startup
        # warm-up clip) crashes with a RuntimeError from that reshape.
        # Padding with silence up to the next full chunk boundary avoids
        # that; the padding-derived tail is trimmed back off afterward.
        pad_len = (-original_len) % chunk_len
        y_padded = np.concatenate([y, np.zeros(pad_len, dtype=y.dtype)]) if pad_len else y

        melody_chunks: list[np.ndarray] = []

        for start in range(0, len(y_padded), chunk_len):
            chunk = y_padded[start:start + chunk_len]
            stereo = np.stack([chunk, chunk])
            wav_tensor = torch.from_numpy(stereo).float()
            with torch.inference_mode():
                _origin, separated = separator.separate_tensor(wav_tensor)
            # "vocals" alone misses purely instrumental passages (common
            # in Ilaiyaraaja-style arrangements, and the whole point of
            # this app is also transcribing a lead instrument's line, not
            # just singing). "other" carries lead instrumental melody;
            # drums/bass are dropped since they only add pitch-tracking noise.
            melody_chunk = (separated["vocals"] + separated["other"]).mean(dim=0).numpy()
            melody_chunks.append(melody_chunk)

            del wav_tensor, _origin, separated, chunk, stereo, melody_chunk
            gc.collect()

        del separator
        gc.collect()

        melody = np.concatenate(melody_chunks) if melody_chunks else np.zeros(0, dtype=np.float32)
        # Trim the padding-derived tail back off, scaled to the model's
        # output sample rate (which may differ from our input sr).
        expected_len = int(round(original_len * samplerate / sr))
        melody = melody[:expected_len]
        return melody, samplerate

    return _fallback_filter(y, sr), sr


def _fallback_filter(y: np.ndarray, sr: int) -> np.ndarray:
    """Crude band-pass around the typical lead vocal/melody range
    (roughly 150Hz-1.2kHz), purely so local dev without Demucs still
    produces a plausible-looking pipeline run. Not a substitute for real
    source separation."""
    from scipy.signal import butter, sosfilt

    sos = butter(4, [150, 1200], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, y)
