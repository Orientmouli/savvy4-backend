"""
End-to-end smoke test on a synthetic, single-voice clip (no Demucs
needed - this is clean monophonic audio to begin with, so the fallback
band-pass "separation" is a no-op in practice). This exercises the real
pitch tracker, beat tracker, tonic detector, segmentation and raga
matcher together, which is the most honest local verification possible
without installing the heavy Demucs/PyTorch dependency.

Does NOT prove real cinema-song accuracy - that needs a real recording
and, critically, Demucs actually installed. See README.
"""

import numpy as np
import soundfile as sf

from app.audio.pipeline import analyze_clip

SR = 22050
TONIC_HZ = 220.0  # A3

# A simple Mohanam-style phrase: Sa Ri2 Ga3 Pa Dha2 Pa Ga3 Sa (offsets from tonic)
MELODY_OFFSETS = [0, 2, 4, 7, 9, 7, 4, 0]
NOTE_SECONDS = 0.45


def synthesize_clip(path):
    samples = []
    for offset in MELODY_OFFSETS * 2:  # repeat so there's enough material to analyze
        freq = TONIC_HZ * (2 ** (offset / 12.0))
        n = int(SR * NOTE_SECONDS)
        t = np.arange(n) / SR
        tone = 0.3 * np.sin(2 * np.pi * freq * t)
        # Sharp-ish attack + decay envelope so beat tracking has onset cues.
        envelope = np.ones(n)
        attack = int(SR * 0.01)
        envelope[:attack] = np.linspace(0, 1, attack)
        envelope[-attack:] = np.linspace(1, 0, attack)
        samples.append(tone * envelope)
    audio = np.concatenate(samples).astype(np.float32)
    sf.write(path, audio, SR)


def test_pipeline_runs_end_to_end_on_synthetic_mohanam_phrase(tmp_path):
    clip_path = tmp_path / "synthetic_mohanam.wav"
    synthesize_clip(str(clip_path))

    result = analyze_clip(str(clip_path), song_title=None)

    # Tonic should land close to 220Hz (within a semitone or so).
    cents_off = 1200 * np.log2(result.tonic_hz / TONIC_HZ)
    assert abs(cents_off) < 150, f"tonic detected as {result.tonic_hz}Hz, expected ~{TONIC_HZ}Hz"

    assert result.tempo_bpm > 0
    assert len(result.notes) > 0

    swaras_used = {n.swara for n in result.notes}
    # Expect the notation to be built mostly from Mohanam's own notes
    # (Sa Ri2 Ga3 Pa Dha2), since that's what the recognizer should guess
    # for this exact note profile.
    mohanam_labels = {"Sa", "Ri2", "Ga3", "Pa", "Dha2"}
    assert swaras_used.issubset(mohanam_labels) or len(swaras_used - mohanam_labels) <= 1

    print(f"\ntonic={result.tonic_hz:.1f}Hz tempo={result.tempo_bpm:.1f} "
          f"raga={result.raga.name} ({result.raga.source}, conf={result.raga.confidence}) "
          f"notes={[(n.swara, n.octave, n.duration_beats) for n in result.notes]}")
