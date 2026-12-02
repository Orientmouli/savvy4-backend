"""Wires the whole analysis chain together for one uploaded clip."""

import logging
import os

import librosa
import numpy as np

logger = logging.getLogger(__name__)

from app.audio.beat import track_beats
from app.audio.decode import decode_to_wav
from app.audio.pitch import track_pitch
from app.audio.separation import isolate_melody
from app.audio.swara import name_notes, segment_raw_notes
from app.audio.tonic import detect_tonic
from app.config import DEFAULT_BEATS_PER_CYCLE, MAX_CLIP_SECONDS
from app.raga.match import identify_raga
from app.raga.ragas import RAGA_DB

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _tonic_hint(freq_hz: float) -> str:
    midi = 69 + 12 * np.log2(freq_hz / 440.0)
    rounded = int(round(midi))
    name = NOTE_NAMES[rounded % 12]
    octave = rounded // 12 - 1
    return f"close to {name}{octave}"


class AnalysisResult:
    def __init__(self, raga, tonic_hz, tempo_bpm, notes, warnings):
        self.raga = raga
        self.tonic_hz = tonic_hz
        self.tonic_note_hint = _tonic_hint(tonic_hz)
        self.tempo_bpm = tempo_bpm
        self.beats_per_cycle = DEFAULT_BEATS_PER_CYCLE
        self.notes = notes
        self.warnings = warnings


def analyze_clip(file_path: str, song_title: str | None = None):
    warnings: list[str] = []

    wav_path = decode_to_wav(file_path, MAX_CLIP_SECONDS)
    try:
        y, sr = librosa.load(wav_path, sr=None, mono=True)
    finally:
        os.remove(wav_path)

    if len(y) < sr * 1.5:
        warnings.append("Clip is very short - results may be unreliable. Aim for 10-15 seconds.")

    melody, msr = isolate_melody(y, sr)
    if msr != sr:
        melody = librosa.resample(melody, orig_sr=msr, target_sr=sr)

    pitch_track = track_pitch(melody, sr)
    voiced_fraction = float(np.mean(pitch_track.voiced)) if len(pitch_track.voiced) else 0.0
    if not np.any(pitch_track.voiced):
        warnings.append("No clear melodic pitch detected - try a clip with a single clear voice/lead instrument.")

    beat_grid = track_beats(melody, sr)
    tonic = detect_tonic(pitch_track)

    raw_notes = segment_raw_notes(pitch_track, tonic.freq_hz)
    offsets = [n.semitone_offset for n in raw_notes]
    durations = [n.end_time - n.start_time for n in raw_notes]

    logger.info(
        "pipeline diagnostics: clip=%.1fs voiced_fraction=%.2f raw_notes=%d tonic_hz=%.1f tempo_bpm=%.1f",
        len(y) / sr, voiced_fraction, len(raw_notes), tonic.freq_hz, beat_grid.tempo_bpm,
    )

    raga_result = identify_raga(offsets, durations, song_title)
    raga_entry = next((r for r in RAGA_DB if r.name == raga_result.name), None)
    raga_notes = raga_entry.notes if raga_entry else None

    if raga_notes is None:
        warnings.append("Could not confidently match a known raga - swaras are shown on the plain chromatic scale instead of snapped to a raga's actual notes.")

    named_notes = name_notes(raw_notes, beat_grid.beat_times, raga_notes)

    return AnalysisResult(
        raga=raga_result,
        tonic_hz=tonic.freq_hz,
        tempo_bpm=beat_grid.tempo_bpm,
        notes=named_notes,
        warnings=warnings,
    )
