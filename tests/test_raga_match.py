from app.raga.match import identify_raga, pitch_class_weights, best_dsp_match
from app.raga.ragas import RAGA_DB, notes_as_set


def test_pitch_class_weights_normalizes_to_one():
    weights = pitch_class_weights([0, 2, 4, 7, 9], [1.0, 1.0, 1.0, 1.0, 1.0])
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_dsp_match_picks_exact_mohanam_profile():
    # Pure Mohanam note usage (Sa Ri2 Ga3 Pa Dha2), nothing outside the set.
    offsets = [0, 2, 4, 7, 9, 7, 4, 2, 0]
    durations = [1.0] * len(offsets)
    weights = pitch_class_weights(offsets, durations)
    raga, confidence = best_dsp_match(weights)
    assert raga.name == "Mohanam"
    assert confidence > 0.9


def test_dsp_match_penalizes_out_of_scale_notes():
    # Mostly Mohanam notes but with an out-of-scale Ma1 (5) thrown in -
    # should still prefer a 7-note raga that actually contains Ma1 over
    # pure Mohanam, or at least score Mohanam lower than the clean case.
    clean_weights = pitch_class_weights([0, 2, 4, 7, 9], [1, 1, 1, 1, 1])
    dirty_weights = pitch_class_weights([0, 2, 4, 5, 7, 9], [1, 1, 1, 1, 1, 1])
    _, clean_conf = best_dsp_match(clean_weights)
    _, dirty_conf = best_dsp_match(dirty_weights)
    assert dirty_conf < clean_conf


def test_identify_raga_prefers_lookup_when_notes_agree():
    # "chinna chinna aasai" -> Sindhubhairavi in the seed lookup. Feed it
    # a note sequence that's broadly within Sindhubhairavi's note set.
    sindhu_notes = RAGA_DB_notes("Sindhubhairavi")
    offsets = list(sindhu_notes) * 3
    durations = [1.0] * len(offsets)
    result = identify_raga(offsets, durations, song_title="Chinna Chinna Aasai")
    assert result.name == "Sindhubhairavi"
    assert result.source == "lookup"


def test_identify_raga_ignores_lookup_when_notes_disagree():
    # Same title, but the actual sung notes are pure Mohanam (totally
    # different note set) - the lookup should NOT override what was
    # actually detected, since that's stronger evidence for *this* clip.
    offsets = [0, 2, 4, 7, 9] * 3
    durations = [1.0] * len(offsets)
    result = identify_raga(offsets, durations, song_title="Chinna Chinna Aasai")
    assert result.source == "dsp"
    assert result.name == "Mohanam"


def test_identify_raga_handles_empty_input():
    result = identify_raga([], [], song_title=None)
    assert result.name == "Unknown"
    assert result.confidence == 0.0


def RAGA_DB_notes(name: str):
    raga = next(r for r in RAGA_DB if r.name == name)
    return notes_as_set(raga)
