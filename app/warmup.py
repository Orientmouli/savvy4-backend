"""Runs the full analysis pipeline once, on a throwaway synthetic clip,
right after the process starts.

librosa/numba/scipy JIT-compile several of their inner kernels on first
use - that one-time cost (a few seconds) would otherwise land on
whichever real user happens to send the first request after a deploy or
a free-tier wake-from-sleep. Paying it at startup instead means every
real request gets the already-warm, fast path.
"""

import logging
import os
import tempfile

import numpy as np
import soundfile as sf

from app.audio.pipeline import analyze_clip

logger = logging.getLogger(__name__)


def _synthesize_warmup_clip(path: str) -> None:
    sr = 22050
    t = np.arange(int(sr * 2.0)) / sr
    tone = 0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * np.sin(2 * np.pi * 440.0 * t)
    sf.write(path, tone.astype(np.float32), sr)


def warm_up_pipeline() -> None:
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        _synthesize_warmup_clip(path)
        analyze_clip(path, song_title=None)
        logger.info("Pipeline warm-up complete.")
    except Exception:
        logger.exception("Pipeline warm-up failed (non-fatal, first real request will just be slower).")
    finally:
        os.remove(path)
