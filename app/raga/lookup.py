"""
Curated song-title -> raga lookup.

SEED DATA, NOT AUTHORITATIVE. These are commonly-cited attributions from
Carnatic/film-music reference lists, included to demonstrate and test the
"prefer the known answer over the DSP guess" path. Treat every entry as
unverified until a human familiar with the specific recording confirms it,
and expand this table over time - that's the intended way to improve raga
accuracy for well-known songs without having to improve the DSP matcher.

Keys are normalized (lowercased, punctuation stripped) song titles.
"""

import re

SEED_LOOKUP: dict[str, str] = {
    "chinna chinna aasai": "Sindhubhairavi",
    "ennavale": "Hamsadhwani",
    "vellai pookal": "Shanmukhapriya",
    "anjali anjali": "Gowrimanohari",
    "porale ponnuthayi": "Shuddhasaveri",
    "thenpandi cheemayile": "Kharaharapriya",
}


def normalize_title(title: str) -> str:
    t = title.lower().strip()
    t = re.sub(r"[^a-z0-9 ]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def lookup_raga(song_title: str) -> str | None:
    if not song_title:
        return None
    return SEED_LOOKUP.get(normalize_title(song_title))
