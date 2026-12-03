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
    rejoined = _rejoin_adjacent_same_pitch(merged)

    # pYIN occasionally locks onto a harmonic/subharmonic for a short
    # burst (most often right near its fmin floor) and reports a note a
    # full octave away from the real pitch before snapping back - a
    # genuine melodic register change holds for much longer than that.
    # On a real polyphonic film-song mix (even after Demucs separation,
    # which is never perfect) this was producing swara sheets with
    # implausible octave jumps on nearly a third of all note-to-note
    # transitions. Fold short-lived octave outliers back into whichever
    # longer neighbour they actually belong to, then re-merge anything
    # that collapses into an identical adjacent note as a result.
    corrected = _correct_octave_outliers(rejoined)
    return _rejoin_adjacent_same_pitch(corrected)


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


# Above this duration, a note is treated as a real, deliberately-held
# pitch rather than a tracker glitch - even one spanning a brief octave
# excursion wouldn't get "corrected" away.
MAX_OCTAVE_OUTLIER_SECONDS = 0.4


def _correct_octave_outliers(notes: list[RawNote]) -> list[RawNote]:
    """Snaps a short note's octave to match a longer neighbour's when the
    two share a pitch class (same swara) exactly one octave apart - the
    textbook signature of a pitch-tracker octave error, as opposed to a
    real register change, which doesn't un-happen a few hundred ms later."""
    if len(notes) < 2:
        return notes

    fixed = list(notes)
    for i, cur in enumerate(fixed):
        duration = cur.end_time - cur.start_time
        if duration > MAX_OCTAVE_OUTLIER_SECONDS:
            continue
        neighbors = [fixed[i - 1]] if i > 0 else []
        if i + 1 < len(fixed):
            neighbors.append(fixed[i + 1])
        for neighbor in neighbors:
            if (
                (neighbor.end_time - neighbor.start_time) > MAX_OCTAVE_OUTLIER_SECONDS
                and neighbor.semitone_offset % 12 == cur.semitone_offset % 12
                and abs(neighbor.semitone_offset - cur.semitone_offset) == 12
            ):
                fixed[i] = RawNote(cur.start_time, cur.end_time, neighbor.semitone_offset)
                break
    return fixed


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
