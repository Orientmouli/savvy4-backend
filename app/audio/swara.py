"""
Turns a raw pitch track into a sequence of discrete, named, timed notes.

Two-pass approach:
  1. Quantize each voiced frame to the nearest chromatic semitone from the
     tonic and segment into runs -> gives a provisional semitone-offset
     sequence used purely to feed raga identification.
  2. Once a raga is known (or guessed), re-snap each note's pitch to the
     *nearest note that raga actually contains* rather than the nearest
     chromatic semitone. This is the key behavioural difference from
     SAVVY3: notes are forced onto a real scale instead of free-floating
     chromatically, which is both more correct Carnatic practice and more
     legible/playable on an instrument tuned to that raga.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from app.audio.beat import seconds_to_beats
from app.audio.pitch import PitchTrack
from app.config import MIN_NOTE_SECONDS

GENERIC_LABELS = {
    0: "Sa", 1: "Ri1", 2: "Ri2", 3: "Ga2", 4: "Ga3", 5: "Ma1",
    6: "Ma2", 7: "Pa", 8: "Dha1", 9: "Dha2", 10: "Ni2", 11: "Ni3",
}


@dataclass
class RawNote:
    start_time: float
    end_time: float
    semitone_offset: int  # may be negative or >11; raw (not mod 12)


@dataclass
class NamedNote:
    swara: str
    octave: int  # 0 = same octave as tonic, +1/-1 etc.
    start_beat: float
    duration_beats: float


def _freq_to_semitone_offset(freq: float, tonic_freq: float) -> float:
    return 12.0 * np.log2(freq / tonic_freq)


def segment_raw_notes(track: PitchTrack, tonic_freq: float) -> list[RawNote]:
    offsets = np.full(len(track.f0), np.nan)
    voiced_idx = np.where(track.voiced)[0]
    offsets[voiced_idx] = _freq_to_semitone_offset(track.f0[voiced_idx], tonic_freq)

    frame_seconds = float(track.times[1] - track.times[0]) if len(track.times) > 1 else 0.0
    offsets = _fold_octave_drift(offsets, frame_seconds)
    rounded = np.round(offsets)

    notes: list[RawNote] = []
    run_start_i = None
    run_class = None

    def flush(end_i):
        nonlocal run_start_i, run_class
        if run_start_i is None:
            return
        start_t = track.times[run_start_i]
        end_t = track.times[min(end_i, len(track.times) - 1)]
        if end_t - start_t >= MIN_NOTE_SECONDS:
            notes.append(RawNote(start_t, end_t, int(run_class)))
        run_start_i, run_class = None, None

    for i in range(len(rounded)):
        if np.isnan(rounded[i]):
            flush(i)
            continue
        cls = rounded[i]
        if run_class is None:
            run_start_i, run_class = i, cls
        elif cls != run_class:
            flush(i)
            run_start_i, run_class = i, cls
    flush(len(rounded))

    # Merge any note still shorter than MIN_NOTE_SECONDS into its
    # predecessor (handles the tail run, and residual jitter the
    # frame-level filter above didn't catch at segment boundaries).
    merged: list[RawNote] = []
    for n in notes:
        if merged and (n.end_time - n.start_time) < MIN_NOTE_SECONDS:
            prev = merged[-1]
            merged[-1] = RawNote(prev.start_time, n.end_time, prev.semitone_offset)
        else:
            merged.append(n)

    # A single bad frame (brief pitch-tracker jitter) gets dropped by the
    # MIN_NOTE_SECONDS filter above *without* leaving a note behind, which
    # otherwise splits one genuine held note into two adjacent notes of
    # the same pitch with a tiny silent gap between them. Re-merge those.
    return _rejoin_adjacent_same_pitch(merged)


def _rejoin_adjacent_same_pitch(notes: list[RawNote]) -> list[RawNote]:
    rejoined: list[RawNote] = []
    for n in notes:
        if (
            rejoined
            and rejoined[-1].semitone_offset == n.semitone_offset
            and (n.start_time - rejoined[-1].end_time) < MIN_NOTE_SECONDS
        ):
            prev = rejoined[-1]
            rejoined[-1] = RawNote(prev.start_time, n.end_time, prev.semitone_offset)
        else:
            rejoined.append(n)
    return rejoined


# Needs to be several times longer than the wrong-octave passages this
# is meant to catch (measured up to ~1s on a real song), or the glitch
# itself can dominate the window's median instead of being outvoted by
# the surrounding correct-register context. Still short enough that a
# genuine, deliberate multi-second register shift in the melody survives.
OCTAVE_DRIFT_WINDOW_SECONDS = 3.0


def _fold_octave_drift(offsets: np.ndarray, frame_seconds: float) -> np.ndarray:
    """pYIN occasionally locks onto a harmonic/subharmonic for a short
    passage (most often right near its fmin floor) and reports several
    consecutive notes a full octave (or two) away from the melody's real
    register before recovering - not a single bad frame (already merged
    away above), but a genuine short run of distinct notes, so a
    same-neighbour pitch-class check can't catch it: its neighbours
    within the run are also wrong.

    Folds each voiced frame by whichever multiple of 12 semitones brings
    it closest to a long-window median of the surrounding track, which
    tracks the melody's actual register without being fooled by an
    excursion much shorter than the window. Only the octave component is
    touched - genuine in-register melodic movement, including fast
    gamakas, lands within +/-6 semitones of the local median and is left
    exactly as detected."""
    if frame_seconds <= 0:
        return offsets

    window = int(round(OCTAVE_DRIFT_WINDOW_SECONDS / frame_seconds))
    window = max(3, window | 1)  # odd, so the window is centered

    folded = offsets.copy()
    n = len(offsets)
    i = 0
    while i < n:
        if np.isnan(offsets[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isnan(offsets[j]):
            j += 1
        run = offsets[i:j]
        # A voiced run shorter than the window has no long-term trend to
        # speak of - its own median is the best available reference.
        reference = (
            median_filter(run, size=window, mode="nearest")
            if len(run) >= window
            else np.full(len(run), np.median(run))
        )
        k = np.round((run - reference) / 12.0)
        folded[i:j] = run - 12 * k
        i = j
    return folded


def nearest_raga_note(semitone_offset: int, raga_notes: dict) -> tuple[int, str]:
    """Snaps a raw (possibly out-of-scale, e.g. gamaka overshoot or
    tracker error) semitone offset to the closest note the raga contains,
    preserving octave."""
    octave, cls = divmod(semitone_offset, 12)
    if cls in raga_notes:
        return semitone_offset, raga_notes[cls]
    best_cls = min(raga_notes.keys(), key=lambda c: min(abs(c - cls), 12 - abs(c - cls)))
    return octave * 12 + best_cls, raga_notes[best_cls]


def name_notes(
    raw_notes: list[RawNote],
    beat_times: np.ndarray,
    raga_notes: dict | None,
) -> list[NamedNote]:
    named: list[NamedNote] = []
    for n in raw_notes:
        offset = n.semitone_offset
        if raga_notes:
            offset, label = nearest_raga_note(offset, raga_notes)
        else:
            octave, cls = divmod(offset, 12)
            label = GENERIC_LABELS[cls]
            offset = octave * 12 + cls

        octave = offset // 12
        start_beat = seconds_to_beats(n.start_time, beat_times)
        end_beat = seconds_to_beats(n.end_time, beat_times)
        duration = max(0.25, round((end_beat - start_beat) * 4) / 4)
        named.append(NamedNote(label, int(octave), round(start_beat, 2), duration))
    return named
