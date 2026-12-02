"""In-memory background job store for long (full-song) analysis requests.

A single-process, single-instance store is enough here: this is a
personal-use backend (one Render Standard instance, WEB_CONCURRENCY=1,
no autoscaling), not a multi-tenant service. Jobs are pruned after an
hour so memory doesn't grow unbounded across a long-running process.
"""

import logging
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
