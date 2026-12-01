"""
Raga note-set signatures used for DSP-based raga matching.

Each entry maps a semitone offset from Sa (0-11, 12-TET approximation -
see README "Known limitations" re: just intonation / gamaka nuance) to
the conventional swara label *as used in that specific raga*. The same
semitone can be called a different swara name in different ragas (e.g.
offset 6 is "Ma2" in Kalyani but doesn't appear at all in Shankarabharanam),
which is why this is per-raga rather than one global label table.

This is a deliberately small, curated starting set covering ragas that
are common in Carnatic music and frequently used as the melodic basis of
film songs. It is NOT exhaustive (there are 72 melakarta ragas and
hundreds of janya ragas) - add more entries here as needed. Vakra
(zig-zag) ragas, where the ascending/descending note order isn't a
simple run, are noted but still matched by note-set only in v1.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Raga:
    name: str
    notes: dict  # semitone offset (0-11) -> swara label, e.g. {0: "Sa", 2: "Ri2", ...}
    arohana: str  # display-only ascending line
    avarohana: str  # display-only descending line
    is_vakra: bool = False  # true if real asc/desc order isn't a plain run of `notes`


RAGA_DB: list[Raga] = [
    Raga(
        "Shankarabharanam",
        {0: "Sa", 2: "Ri2", 4: "Ga3", 5: "Ma1", 7: "Pa", 9: "Dha2", 11: "Ni3"},
        "Sa Ri2 Ga3 Ma1 Pa Dha2 Ni3 Sa'",
        ",Sa Ni3 Dha2 Pa Ma1 Ga3 Ri2 Sa",
    ),
    Raga(
        "Kalyani",
        {0: "Sa", 2: "Ri2", 4: "Ga3", 6: "Ma2", 7: "Pa", 9: "Dha2", 11: "Ni3"},
        "Sa Ri2 Ga3 Ma2 Pa Dha2 Ni3 Sa'",
        ",Sa Ni3 Dha2 Pa Ma2 Ga3 Ri2 Sa",
    ),
    Raga(
        "Mohanam",
        {0: "Sa", 2: "Ri2", 4: "Ga3", 7: "Pa", 9: "Dha2"},
        "Sa Ri2 Ga3 Pa Dha2 Sa'",
        ",Sa Dha2 Pa Ga3 Ri2 Sa",
    ),
    Raga(
        "Hamsadhwani",
        {0: "Sa", 2: "Ri2", 4: "Ga3", 7: "Pa", 11: "Ni3"},
        "Sa Ri2 Ga3 Pa Ni3 Sa'",
        ",Sa Ni3 Pa Ga3 Ri2 Sa",
    ),
    Raga(
        "Hindolam",
        {0: "Sa", 3: "Ga2", 5: "Ma1", 8: "Dha1", 10: "Ni2"},
        "Sa Ga2 Ma1 Dha1 Ni2 Sa'",
        ",Sa Ni2 Dha1 Ma1 Ga2 Sa",
    ),
    Raga(
        "Abheri",
        {0: "Sa", 3: "Ga2", 5: "Ma1", 7: "Pa", 10: "Ni2"},
        "Sa Ga2 Ma1 Pa Ni2 Sa'",
        ",Sa Ni2 Dha1 Pa Ma1 Ga2 Ri2 Sa",
        is_vakra=True,
    ),
    Raga(
        "Kharaharapriya",
        {0: "Sa", 2: "Ri2", 3: "Ga2", 5: "Ma1", 7: "Pa", 9: "Dha2", 10: "Ni2"},
        "Sa Ri2 Ga2 Ma1 Pa Dha2 Ni2 Sa'",
        ",Sa Ni2 Dha2 Pa Ma1 Ga2 Ri2 Sa",
    ),
    Raga(
        "Natabhairavi",
        {0: "Sa", 2: "Ri2", 3: "Ga2", 5: "Ma1", 7: "Pa", 8: "Dha1", 10: "Ni2"},
        "Sa Ri2 Ga2 Ma1 Pa Dha1 Ni2 Sa'",
        ",Sa Ni2 Dha1 Pa Ma1 Ga2 Ri2 Sa",
    ),
    Raga(
        "Sindhubhairavi",
        {0: "Sa", 2: "Ri2", 3: "Ga2", 5: "Ma1", 7: "Pa", 8: "Dha1", 10: "Ni2"},
        "Sa Ri2 Ga2 Ma1 Pa Dha1 Ni2 Sa' (with occasional Ga3/Ni3 in gamaka)",
        ",Sa Ni2 Dha1 Pa Ma1 Ga2 Ri2 Sa",
        is_vakra=True,
    ),
    Raga(
        "Shanmukhapriya",
        {0: "Sa", 2: "Ri2", 3: "Ga2", 6: "Ma2", 7: "Pa", 8: "Dha1", 10: "Ni2"},
        "Sa Ri2 Ga2 Ma2 Pa Dha1 Ni2 Sa'",
        ",Sa Ni2 Dha1 Pa Ma2 Ga2 Ri2 Sa",
    ),
    Raga(
        "Mayamalavagowla",
        {0: "Sa", 1: "Ri1", 4: "Ga3", 5: "Ma1", 7: "Pa", 8: "Dha1", 11: "Ni3"},
        "Sa Ri1 Ga3 Ma1 Pa Dha1 Ni3 Sa'",
        ",Sa Ni3 Dha1 Pa Ma1 Ga3 Ri1 Sa",
    ),
    Raga(
        "Gowrimanohari",
        {0: "Sa", 2: "Ri2", 3: "Ga2", 5: "Ma1", 7: "Pa", 9: "Dha2", 11: "Ni3"},
        "Sa Ri2 Ga2 Ma1 Pa Dha2 Ni3 Sa'",
        ",Sa Ni3 Dha2 Pa Ma1 Ga2 Ri2 Sa",
    ),
    Raga(
        "Shuddhasaveri",
        {0: "Sa", 2: "Ri2", 5: "Ma1", 7: "Pa", 9: "Dha2"},
        "Sa Ri2 Ma1 Pa Dha2 Sa'",
        ",Sa Dha2 Pa Ma1 Ri2 Sa",
    ),
    Raga(
        "Yadukulakambhoji",
        {0: "Sa", 2: "Ri2", 3: "Ga2", 5: "Ma1", 7: "Pa", 9: "Dha2", 10: "Ni2"},
        "Sa Ri2 Ma1 Pa Dha2 Sa' (vakra, Ga/Ni used sparingly)",
        ",Sa Ni2 Dha2 Pa Ma1 Ga2 Ri2 Sa",
        is_vakra=True,
    ),
]


def notes_as_set(raga: Raga) -> set:
    return set(raga.notes.keys())
