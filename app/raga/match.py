"""
Raga identification: combine a DSP note-usage match against RAGA_DB with
the curated title lookup, preferring the lookup when it agrees reasonably
well with what was actually sung/played.
"""

from dataclasses import dataclass

from app.raga.ragas import RAGA_DB, Raga, notes_as_set
from app.raga.lookup import lookup_raga


@dataclass
class RagaResult:
    name: str
    confidence: float  # 0..1, DSP note-set match score
    source: str  # "lookup" | "dsp" | "unknown"
    arohana: str
    avarohana: str


def pitch_class_weights(note_semitone_offsets: list[int], durations: list[float]) -> dict:
    """Builds a 0..1 normalized weight per semitone-class (0-11) from a
    note sequence, weighted by each note's duration so brief noise/jitter
    contributes less than a sustained, deliberate note."""
    weights = {i: 0.0 for i in range(12)}
    total = 0.0
    for offset, dur in zip(note_semitone_offsets, durations):
        cls = offset % 12
        weights[cls] += dur
        total += dur
    if total <= 0:
        return weights
    return {k: v / total for k, v in weights.items()}


def _score(weights: dict, note_set: set) -> float:
    used_classes = {cls for cls, w in weights.items() if w > 0}
    in_set_mass = sum(w for cls, w in weights.items() if cls in note_set)
    out_set_mass = sum(w for cls, w in weights.items() if cls not in note_set)
    # specificity: what fraction of THIS raga's own notes actually got
    # used. Without this, any raga whose note-set is a superset of the
    # notes actually played scores identically to the exact/tightest
    # match (e.g. Shankarabharanam would tie a pure Mohanam phrase, since
    # it contains every Mohanam note too) - specificity breaks that tie
    # in favour of the raga that isn't carrying unused notes.
    specificity = len(used_classes & note_set) / len(note_set) if note_set else 0.0
    return in_set_mass * specificity - 1.5 * out_set_mass


def best_dsp_match(weights: dict) -> tuple[Raga, float]:
    best_raga = None
    best_score = -1.0
    for raga in RAGA_DB:
        score = _score(weights, notes_as_set(raga))
        if score > best_score:
            best_score = score
            best_raga = raga
    confidence = max(0.0, min(1.0, best_score))
    return best_raga, confidence


def identify_raga(
    note_semitone_offsets: list[int],
    durations: list[float],
    song_title: str | None,
) -> RagaResult:
    if not note_semitone_offsets:
        return RagaResult("Unknown", 0.0, "unknown", "", "")

    weights = pitch_class_weights(note_semitone_offsets, durations)
    dsp_raga, dsp_confidence = best_dsp_match(weights)

    looked_up_name = lookup_raga(song_title) if song_title else None
    if looked_up_name:
        matching = next((r for r in RAGA_DB if r.name == looked_up_name), None)
        if matching:
            note_set = notes_as_set(matching)
            agreement = sum(w for cls, w in weights.items() if cls in note_set)
            # Only trust the curated answer if what was actually sung is at
            # least broadly consistent with that raga's notes - otherwise
            # the song-ID match (title) may be wrong, or this is a cover/
            # remix that doesn't follow the original's raga.
            if agreement >= 0.75:
                return RagaResult(
                    matching.name, round(agreement, 2), "lookup",
                    matching.arohana, matching.avarohana,
                )

    if dsp_raga is None:
        return RagaResult("Unknown", 0.0, "unknown", "", "")

    return RagaResult(
        dsp_raga.name, round(dsp_confidence, 2), "dsp",
        dsp_raga.arohana, dsp_raga.avarohana,
    )
