"""Pitch tracking on a (ideally melody-isolated) mono audio signal."""

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class PitchTrack:
    times: np.ndarray       # seconds, one per frame
    f0: np.ndarray          # Hz, NaN where unvoiced
    voiced: np.ndarray      # bool per frame


def track_pitch(y: np.ndarray, sr: int) -> PitchTrack:
    """Runs pYIN (a real monophonic pitch tracker, unlike naive
    autocorrelation) over the signal. Expects a mono, ideally
    vocal/melody-isolated signal - running this on a full polyphonic mix
    will still be noisy, same as any pitch tracker."""
    fmin = librosa.note_to_hz("C2")   # ~65 Hz
    fmax = librosa.note_to_hz("C6")   # ~1047 Hz

    f0, voiced_flag, _voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr,
        frame_length=2048, hop_length=512,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=512)
    voiced = voiced_flag.astype(bool) & ~np.isnan(f0)
    return PitchTrack(times=times, f0=f0, voiced=voiced)
