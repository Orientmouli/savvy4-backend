import numpy as np

from app.audio.pitch import PitchTrack
from app.audio.swara import name_notes, segment_raw_notes
from app.raga.ragas import RAGA_DB


def make_track(semitone_offsets_per_frame, tonic_freq=220.0, hop=0.05):
    n = len(semitone_offsets_per_frame)
    times = np.arange(n) * hop
    freqs = np.array([
        tonic_freq * (2 ** (s / 12.0)) if s is not None else np.nan
        for s in semitone_offsets_per_frame
    ])
    voiced = np.array([s is not None for s in semitone_offsets_per_frame])
    return PitchTrack(times=times, f0=freqs, voiced=voiced), tonic_freq


def test_segment_raw_notes_merges_stable_run_into_one_note():
    # 10 frames at Sa (offset 0), then 10 frames at Pa (offset 7).
    track, tonic = make_track([0] * 10 + [7] * 10)
    notes = segment_raw_notes(track, tonic)
    assert len(notes) == 2
    assert notes[0].semitone_offset == 0
    assert notes[1].semitone_offset == 7


def test_segment_raw_notes_drops_single_frame_jitter():
    # A single stray frame in the middle of a steady Sa run shouldn't
    # split it into three notes.
    offsets = [0] * 8 + [1] + [0] * 8
    track, tonic = make_track(offsets)
    notes = segment_raw_notes(track, tonic)
    assert len(notes) == 1
    assert notes[0].semitone_offset == 0


def test_segment_raw_notes_handles_silence_gaps():
    offsets = [0] * 10 + [None] * 5 + [4] * 10
    track, tonic = make_track(offsets)
    notes = segment_raw_notes(track, tonic)
    assert len(notes) == 2
    assert notes[0].semitone_offset == 0
    assert notes[1].semitone_offset == 4


def test_name_notes_snaps_to_raga_when_known():
    track, tonic = make_track([0] * 10 + [3] * 10)  # Sa, then a Ga2-ish wobble
    raw = segment_raw_notes(track, tonic)
    mohanam = next(r for r in RAGA_DB if r.name == "Mohanam")  # has no note at offset 3
    beat_times = np.array([0.0, 1.0, 2.0])
    named = name_notes(raw, beat_times, mohanam.notes)
    # offset 3 isn't in Mohanam -> should snap to the nearest note Mohanam
    # actually has (Ga3 at offset 4, or Sa at 0 - both distance 1 vs 3;
    # tie-break goes to whichever the min() finds first, but the key
    # assertion is that it's NOT left as an out-of-scale note).
    assert all(n.swara in mohanam.notes.values() for n in named)


def test_segment_raw_notes_corrects_brief_octave_outlier():
    # A long Sa run, a brief burst an octave down (pYIN locking onto a
    # subharmonic - short-lived, but past the single-frame-jitter filter),
    # then back to the same Sa. Should read as one held Sa note, not three
    # notes with a spurious octave jump in the middle.
    offsets = [0] * 10 + [-12] * 3 + [0] * 10
    track, tonic = make_track(offsets)
    notes = segment_raw_notes(track, tonic)
    assert len(notes) == 1
    assert notes[0].semitone_offset == 0


def test_segment_raw_notes_keeps_a_sustained_octave_change():
    # A long run genuinely an octave apart (e.g. a real register shift)
    # should NOT be corrected away - only brief outliers are.
    offsets = [0] * 10 + [-12] * 10
    track, tonic = make_track(offsets)
    notes = segment_raw_notes(track, tonic)
    assert len(notes) == 2
    assert notes[0].semitone_offset == 0
    assert notes[1].semitone_offset == -12


def test_segment_raw_notes_folds_a_multi_note_octave_drift_run():
    # The failure mode actually seen on a real song: a short passage of
    # SEVERAL different notes all reported a full octave low (not one
    # repeated pitch), surrounded by a long, stable melodic phrase in the
    # normal register. A same-neighbour pitch-class check can't catch
    # this (the notes inside the bad run don't match each other either),
    # but it should still all fold back into the normal register.
    phrase = [0, 2, 4, 7, 4, 2, 0]
    stable = phrase * 4  # ~2.8s of normal-register context on each side
    drifted_run = [o - 12 for o in [0, 2, 4]]  # same notes, an octave low
    offsets = []
    for o in stable:
        offsets += [o] * 5
    for o in drifted_run:
        offsets += [o] * 5
    for o in stable:
        offsets += [o] * 5

    track, tonic = make_track(offsets, hop=0.05)
    notes = segment_raw_notes(track, tonic)
    # Nothing should have landed a full octave (or more) below the
    # established register.
    assert all(n.semitone_offset > -9 for n in notes)


def test_name_notes_falls_back_to_generic_labels_without_raga():
    track, tonic = make_track([0] * 10, hop=0.05)
    raw = segment_raw_notes(track, tonic)
    beat_times = np.array([0.0, 1.0])
    named = name_notes(raw, beat_times, None)
    assert named[0].swara == "Sa"
