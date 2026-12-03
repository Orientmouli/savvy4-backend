import asyncio
import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.audio.pipeline import analyze_clip
from app.jobs import (
    create_job,
    create_separate_job,
    create_transcribe_job,
    get_job,
    get_separate_job,
    get_transcribe_job,
    run_analyze_job,
    run_separate_job,
    run_transcribe_job,
)
from app.network.audd import identify_song
from app.response import build_analyze_response
from app.schema import AnalyzeResponse, JobCreatedOut, JobStatusOut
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

        return build_analyze_response(song, result)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/jobs/analyze", response_model=JobCreatedOut)
async def create_analyze_job(file: UploadFile = File(...)):
    """Starts a background analysis job for a longer (e.g. full-song,
    several-minute) capture and returns immediately with a job id to
    poll - a single synchronous request isn't practical once Demucs
    separation on a multi-minute clip can take several minutes."""
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    job = create_job()
    asyncio.create_task(run_in_threadpool(run_analyze_job, job.id, tmp_path))
    return JobCreatedOut(job_id=job.id)


@app.get("/jobs/analyze/{job_id}", response_model=JobStatusOut)
async def get_analyze_job(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown or expired job id")
    return JobStatusOut(status=job.status, result=job.result, error=job.error)


@app.post("/debug/separate")
async def create_separate_debug_job(file: UploadFile = File(...)):
    """Diagnostic-only: runs just the melody-isolation step (Demucs or
    the crude fallback) and returns the raw isolated audio, so a genuine
    separation-quality problem can be told apart from a pitch-tracking
    bug further down the pipeline by actually listening to it."""
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    job = create_separate_job()
    asyncio.create_task(run_in_threadpool(run_separate_job, job.id, tmp_path))
    return {"job_id": job.id}


@app.get("/debug/separate/{job_id}")
async def get_separate_debug_job(job_id: str):
    job = get_separate_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown or expired job id")
    if job.status == "done":
        return FileResponse(job.output_path, media_type="audio/wav", filename="separated_melody.wav")
    return {"status": job.status, "used_demucs": job.used_demucs, "error": job.error}


@app.post("/debug/transcribe")
async def create_transcribe_debug_job(file: UploadFile = File(...)):
    """Diagnostic-only: finds the beat positions where new sung words
    start, using speech recognition on the isolated vocal. Returns ONLY
    timing (word_start_beats) - never the recognized words themselves,
    since this backend has no license to redistribute song lyrics."""
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    job = create_transcribe_job()
    asyncio.create_task(run_in_threadpool(run_transcribe_job, job.id, tmp_path))
    return {"job_id": job.id}


@app.get("/debug/transcribe/{job_id}")
async def get_transcribe_debug_job(job_id: str):
    job = get_transcribe_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown or expired job id")
    return {
        "status": job.status,
        "word_start_beats": job.word_start_beats,
        "tempo_bpm": job.tempo_bpm,
        "beats_per_cycle": job.beats_per_cycle,
        "error": job.error,
    }
