"""Builds the public AnalyzeResponse shape from internal song/result
objects - shared by the synchronous /analyze endpoint and the
background job path so both stay in sync."""

from app.audio.pipeline import AnalysisResult
from app.network.audd import SongResult
from app.schema import AnalyzeResponse, NoteOut, RagaOut, SongOut


def build_analyze_response(song: SongResult, result: AnalysisResult) -> AnalyzeResponse:
    return AnalyzeResponse(
        song=SongOut(
            found=song.found, title=song.title, artist=song.artist,
            album=song.album, debug_reason=song.debug_reason,
        ),
        raga=RagaOut(
            name=result.raga.name, confidence=result.raga.confidence,
            source=result.raga.source, arohana=result.raga.arohana,
            avarohana=result.raga.avarohana,
        ),
        tonic_hz=round(result.tonic_hz, 1),
        tonic_note_hint=result.tonic_note_hint,
        tempo_bpm=round(result.tempo_bpm, 1),
        beats_per_cycle=result.beats_per_cycle,
        notes=[
            NoteOut(swara=n.swara, octave=n.octave, start_beat=n.start_beat, duration_beats=n.duration_beats)
            for n in result.notes
        ],
        warnings=result.warnings,
    )
