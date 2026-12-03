"""In-memory background job store for long (full-song) analysis requests.

A single-process, single-instance store is enough here: this is a
personal-use backend (one Render Standard instance, WEB_CONCURRENCY=1,
no autoscaling), not a multi-tenant service. Jobs are pruned after an
hour so memory doesn't grow unbounded across a long-running process.
"""

import logging
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from app.network.audd import identify_song
from app.audio.pipeline import analyze_clip
from app.response import build_analyze_response
from app.schema import AnalyzeResponse

logger = logging.getLogger(__name__)

_MAX_JOB_AGE_SECONDS = 3600


@dataclass
class Job:
    id: str
    status: str = "pending"  # pending | processing | done | failed
    result: AnalyzeResponse | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def _prune_old_jobs() -> None:
    cutoff = time.time() - _MAX_JOB_AGE_SECONDS
    with _lock:
        stale = [job_id for job_id, job in _jobs.items() if job.created_at < cutoff]
        for job_id in stale:
            del _jobs[job_id]


def create_job() -> Job:
    _prune_old_jobs()
    job = Job(id=str(uuid.uuid4()))
    with _lock:
        _jobs[job.id] = job
    return job


def get_job(job_id: str) -> Job | None:
    with _lock:
        return _jobs.get(job_id)


def run_analyze_job(job_id: str, tmp_path: str) -> None:
    """Runs the full identify+analyze pipeline for a job. Meant to be
    called off the event loop (run_in_threadpool) - this is the slow,
    CPU-bound path for a multi-minute captured clip."""
    job = get_job(job_id)
    if job is None:
        Path(tmp_path).unlink(missing_ok=True)
        return

    job.status = "processing"
    try:
        song = identify_song(tmp_path)
        result = analyze_clip(tmp_path, song.title if song.found else None)
        job.result = build_analyze_response(song, result)
        job.status = "done"
    except Exception:
        logger.exception("Job %s failed", job_id)
        job.error = "Could not analyze this clip's audio."
        job.status = "failed"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@dataclass
class SeparateJob:
    """Diagnostic-only job: runs just the melody-isolation step and keeps
    the resulting audio around to be downloaded and listened to, so a
    real separation-quality problem can be told apart from a pitch-
    tracking bug further down the pipeline."""
    id: str
    status: str = "pending"  # pending | processing | done | failed
    output_path: str | None = None
    used_demucs: bool | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)


_separate_jobs: dict[str, SeparateJob] = {}


def _prune_old_separate_jobs() -> None:
    cutoff = time.time() - _MAX_JOB_AGE_SECONDS
    with _lock:
        stale = [job_id for job_id, job in _separate_jobs.items() if job.created_at < cutoff]
        for job_id in stale:
            job = _separate_jobs.pop(job_id)
            if job.output_path:
                Path(job.output_path).unlink(missing_ok=True)


def create_separate_job() -> SeparateJob:
    _prune_old_separate_jobs()
    job = SeparateJob(id=str(uuid.uuid4()))
    with _lock:
        _separate_jobs[job.id] = job
    return job


def get_separate_job(job_id: str) -> SeparateJob | None:
    with _lock:
        return _separate_jobs.get(job_id)


@dataclass
class TranscribeJob:
    """Diagnostic-only job: finds the beat positions where new sung
    words start, using speech recognition on the isolated vocal track.
    Deliberately keeps only timing, never the recognized text itself -
    see app/audio/transcribe.py for why."""
    id: str
    status: str = "pending"  # pending | processing | done | failed
    word_start_beats: list[float] | None = None
    tempo_bpm: float | None = None
    beats_per_cycle: int | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)


_transcribe_jobs: dict[str, TranscribeJob] = {}


def _prune_old_transcribe_jobs() -> None:
    cutoff = time.time() - _MAX_JOB_AGE_SECONDS
    with _lock:
        stale = [job_id for job_id, job in _transcribe_jobs.items() if job.created_at < cutoff]
        for job_id in stale:
            del _transcribe_jobs[job_id]


def create_transcribe_job() -> TranscribeJob:
    _prune_old_transcribe_jobs()
    job = TranscribeJob(id=str(uuid.uuid4()))
    with _lock:
        _transcribe_jobs[job.id] = job
    return job


def get_transcribe_job(job_id: str) -> TranscribeJob | None:
    with _lock:
        return _transcribe_jobs.get(job_id)


def run_transcribe_job(job_id: str, tmp_path: str) -> None:
    """Runs isolate_melody() then word-start-time transcription on the
    result, converting each word's start time to a beat position using
    the same beat grid the main pipeline would use for a clip this
    long, so the numbers line up with the swara sheet's line numbers."""
    import librosa
    import soundfile as sf

    from app.audio.beat import seconds_to_beats, track_beats
    from app.audio.decode import decode_to_wav
    from app.audio.separation import isolate_melody
    from app.audio.transcribe import word_start_times
    from app.config import DEFAULT_BEATS_PER_CYCLE, MAX_CLIP_SECONDS

    job = get_transcribe_job(job_id)
    if job is None:
        Path(tmp_path).unlink(missing_ok=True)
        return

    job.status = "processing"
    vocal_path = None
    try:
        wav_path = decode_to_wav(tmp_path, MAX_CLIP_SECONDS)
        try:
            y, sr = librosa.load(wav_path, sr=None, mono=True)
        finally:
            Path(wav_path).unlink(missing_ok=True)

        melody, msr, _ = isolate_melody(y, sr)
        beat_grid = track_beats(melody, msr)

        fd, vocal_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(vocal_path, melody, msr)

        starts = word_start_times(vocal_path)

        job.word_start_beats = sorted(
            round(seconds_to_beats(t, beat_grid.beat_times), 2) for t in starts
        )
        job.tempo_bpm = round(beat_grid.tempo_bpm, 1)
        job.beats_per_cycle = DEFAULT_BEATS_PER_CYCLE
        job.status = "done"
    except Exception:
        logger.exception("Transcribe-debug job %s failed", job_id)
        job.error = "Could not transcribe this clip's audio."
        job.status = "failed"
    finally:
        if vocal_path:
            Path(vocal_path).unlink(missing_ok=True)
        Path(tmp_path).unlink(missing_ok=True)


def run_separate_job(job_id: str, tmp_path: str) -> None:
    """Runs just isolate_melody() and writes the result to a WAV file for
    the job to serve - same decode/separate steps analyze_clip uses, with
    everything downstream of separation skipped."""
    import librosa
    import soundfile as sf

    from app.audio.decode import decode_to_wav
    from app.audio.separation import isolate_melody
    from app.config import MAX_CLIP_SECONDS

    job = get_separate_job(job_id)
    if job is None:
        Path(tmp_path).unlink(missing_ok=True)
        return

    job.status = "processing"
    try:
        wav_path = decode_to_wav(tmp_path, MAX_CLIP_SECONDS)
        try:
            y, sr = librosa.load(wav_path, sr=None, mono=True)
        finally:
            Path(wav_path).unlink(missing_ok=True)

        melody, msr, used_demucs = isolate_melody(y, sr)
        fd, out_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(out_path, melody, msr)

        job.output_path = out_path
        job.used_demucs = used_demucs
        job.status = "done"
    except Exception:
        logger.exception("Separate-debug job %s failed", job_id)
        job.error = "Could not separate this clip's audio."
        job.status = "failed"
    finally:
        Path(tmp_path).unlink(missing_ok=True)
