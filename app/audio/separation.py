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

# Demucs's own internal chunking (split=True, the default) does not bound
# total memory - apply_model submits every chunk as a future before
# consuming any result, and allocates full-length output arrays. A real
# ~90-150s capture OOM'd this server's 2GB instance when fed to Demucs
# in one call. Chunking the audio ourselves first, one bounded piece at
# a time with an explicit gc.collect() between pieces, is what actually
# bounds memory regardless of total clip length.
CHUNK_SECONDS = 20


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
        import librosa
        import torch
        from demucs.api import Separator

        torch.set_num_threads(1)  # predictable, lower peak memory over parallelism
        # Deliberately NOT passing segment= here: overriding it to a
        # value that doesn't match the model's own native segment (the
        # htdemucs model used here is natively trained at ~7.8s) breaks
        # an internal .view() reshape in its forward pass with a
        # RuntimeError - confirmed in production logs. Leaving it unset
        # lets split=True (the default) chunk safely with the model's
        # own correct segment length instead.
        separator = Separator(model="htdemucs", jobs=0, shifts=1)
        samplerate = separator.samplerate  # the model's native rate (44100Hz)

        # Demucs does NOT resample internally - unlike it says in its own
        # docs, there is no resampling in forward(). Without this, audio
        # at any rate other than the model's native rate gets silently
        # treated as if it already were, corrupting pitch and tempo
        # (e.g. our 22050Hz clips were effectively being read as if they
        # were half-speed 44100Hz audio). Resample ourselves first.
        y_native = librosa.resample(y, orig_sr=sr, target_sr=samplerate) if sr != samplerate else y

        chunk_len = int(CHUNK_SECONDS * samplerate)
        melody_chunks: list[np.ndarray] = []

        for start in range(0, len(y_native), chunk_len):
            chunk = y_native[start:start + chunk_len]
            if len(chunk) == 0:
                continue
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
