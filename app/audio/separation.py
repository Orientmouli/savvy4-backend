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

import logging

import numpy as np

logger = logging.getLogger(__name__)

_demucs_available: bool | None = None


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

        # segment=10: forces Demucs to split long audio into bounded
        # 10s chunks internally (split=True is the default, but leaving
        # segment=None lets it fall back to an unbounded/CLI-only
        # default). A ~93s real capture OOM'd the whole process on this
        # server's 2GB RAM without this - a 3-5 minute full-song capture
        # would be far worse. jobs=0/shifts=1 keep this to one pass with
        # no extra parallel-worker memory cost.
        separator = Separator(model="htdemucs", segment=10, jobs=0, shifts=1)
        stereo = np.stack([y, y]) if y.ndim == 1 else y
        wav_tensor = torch.from_numpy(stereo).float()
        _origin, separated = separator.separate_tensor(wav_tensor)
        # "vocals" alone misses purely instrumental passages (common in
        # Ilaiyaraaja-style arrangements, and the whole point of this app
        # is also transcribing a lead instrument's line, not just singing).
        # "other" carries lead instrumental melody; drums/bass are dropped
        # since they only add noise for pitch tracking.
        melody = (separated["vocals"] + separated["other"]).mean(dim=0).numpy()
        samplerate = separator.samplerate
        del wav_tensor, _origin, separated, separator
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
