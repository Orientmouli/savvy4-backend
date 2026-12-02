import asyncio
import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.audio.pipeline import analyze_clip
from app.network.audd import identify_song
from app.schema import AnalyzeResponse, NoteOut, RagaOut, SongOut
from app.warmup import warm_up_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Savvy4 Carnatic Notation Backend")


@app.on_event("startup")
async def _start_warmup():
    # Fire-and-forget: don't delay startup/health checks on this, but get
    # the JIT warm-up done in the background before a real request needs it.
    asyncio.create_task(run_in_threadpool(warm_up_pipeline))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    suffix = Path(file.filename or "clip.m4a").suffix or ".m4a"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        song = await run_in_threadpool(identify_song, tmp_path)

        try:
            result = await run_in_threadpool(
                analyze_clip, tmp_path, song.title if song.found else None
            )
        except Exception:
            logger.exception("Audio analysis failed for %s", file.filename)
            raise HTTPException(status_code=422, detail="Could not analyze this clip's audio.")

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
    finally:
        Path(tmp_path).unlink(missing_ok=True)
