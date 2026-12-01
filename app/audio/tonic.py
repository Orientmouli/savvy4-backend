"""
Tonic (Sa) detection.

Unlike SAVVY3's old approach (just "whichever pitch-class occurs in the
most frames"), this weights by how long each pitch is *held steady*,
since in Indian classical music the tonic/drone tends to be the note
melodic phrases rest and resolve on - a long steady frame-run is much
stronger evidence of "this is Sa" than a frame that happens to pass
through a pitch class briefly while sliding between notes (gamaka).
"""

from dataclasses import dataclass

import numpy as np

from app.audio.pitch import PitchTrack

STABLE_SEMITONE_TOLERANCE = 0.4  # how much a run is allowed to drift and still count as "held"


def freq_to_midi(freq: np.ndarray) -> np.ndarray:
    return 69 + 12 * np.log2(freq / 440.0)


@dataclass
class TonicResult:
    freq_hz: float
    midi: int


def detect_tonic(track: PitchTrack) -> TonicResult:
    voiced_idx = np.where(track.voiced)[0]
    if len(voiced_idx) == 0:
        return TonicResult(freq_hz=146.8, midi=48)  # arbitrary fallback (D3)

    midi_vals = freq_to_midi(track.f0)

    class_hold_seconds = np.zeros(12)
    class_freq_sum = np.zeros(12)
    class_freq_n = np.zeros(12)

    run_start = None
    run_vals = []

    def flush_run(end_idx):
        nonlocal run_start, run_vals
        if run_start is None or len(run_vals) < 2:
            run_start, run_vals = None, []
            return
        duration = track.times[end_idx - 1] - track.times[run_start]
        if duration <= 0:
            run_start, run_vals = None, []
            return
        avg_midi = float(np.mean(run_vals))
        pitch_class = int(round(avg_midi)) % 12
        class_hold_seconds[pitch_class] += duration
        freq = 440.0 * (2.0 ** ((avg_midi - 69.0) / 12.0))
        class_freq_sum[pitch_class] += freq
        class_freq_n[pitch_class] += 1
        run_start, run_vals = None, []

    prev_midi = None
    for i in range(len(track.f0)):
        if not track.voiced[i] or np.isnan(midi_vals[i]):
            flush_run(i)
            prev_midi = None
            continue
        m = midi_vals[i]
        if prev_midi is not None and abs(m - prev_midi) > STABLE_SEMITONE_TOLERANCE:
            flush_run(i)
        if run_start is None:
            run_start = i
            run_vals = []
        run_vals.append(m)
        prev_midi = m
    flush_run(len(track.f0))

    if class_hold_seconds.sum() == 0:
        # No stable runs found at all (very ornamented/fast passage) -
        # fall back to the simple pitch-class histogram as SAVVY3 did,
        # better than nothing.
        classes = (np.round(midi_vals[voiced_idx]).astype(int)) % 12
        counts = np.bincount(classes, minlength=12)
        best = int(np.argmax(counts))
        freqs = track.f0[voiced_idx][classes == best]
        return TonicResult(freq_hz=float(np.mean(freqs)), midi=best)

    best_class = int(np.argmax(class_hold_seconds))
    avg_freq = class_freq_sum[best_class] / max(1, class_freq_n[best_class])
    return TonicResult(freq_hz=float(avg_freq), midi=best_class)
