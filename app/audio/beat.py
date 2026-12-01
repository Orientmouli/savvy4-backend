"""Tempo/beat tracking, so notes can carry a real duration."""

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class BeatGrid:
    tempo_bpm: float
    beat_times: np.ndarray  # seconds


def track_beats(y: np.ndarray, sr: int) -> BeatGrid:
    # Passing a precomputed onset envelope is noticeably more reliable
    # than letting beat_track compute it internally from `y=` directly -
    # the latter returned a flat 0 tempo on some clean/sparse-onset test
    # clips even though onset strength clearly showed periodic peaks.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    tempo_val = float(tempo) if np.ndim(tempo) == 0 else float(tempo[0])

    if len(beat_times) < 2:
        # Too short/quiet a clip for beat tracking to lock on - fall back
        # to a flat grid derived from the tempo estimate (or a sane
        # default) so duration math downstream still has something to
        # divide by instead of crashing.
        beat_len = 60.0 / tempo_val if tempo_val > 0 else 0.5
        n = max(2, int(len(y) / sr / beat_len) + 1)
        beat_times = np.arange(n) * beat_len

    return BeatGrid(tempo_bpm=tempo_val, beat_times=beat_times)


def seconds_to_beats(t: float, beat_times: np.ndarray) -> float:
    """Converts an absolute time to a fractional beat position by
    interpolating against the detected beat grid."""
    if len(beat_times) < 2:
        return 0.0
    return float(np.interp(t, beat_times, np.arange(len(beat_times))))
