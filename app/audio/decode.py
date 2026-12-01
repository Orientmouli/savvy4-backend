"""Decodes an uploaded clip (m4a/mp4/3gp/whatever the phone recorded) to a
plain WAV via ffmpeg before librosa ever sees it.

librosa.load() tries libsndfile (PySoundFile) first, which can't read
AAC/m4a at all, then silently falls back to audioread's pure-Python decode
path - which is drastically slower (and on a CPU-starved free-tier host,
effectively hangs). Doing the decode ourselves with ffmpeg is fast, and
WAV is something libsndfile reads natively and quickly.
"""

import subprocess
import tempfile

TARGET_SR = 22050


def decode_to_wav(src_path: str, max_seconds: float) -> str:
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    import os
    os.close(fd)

    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", src_path,
            "-t", str(max_seconds),
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "-f", "wav",
            wav_path,
        ],
        capture_output=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed: {result.stderr.decode(errors='replace')[-2000:]}")

    return wav_path
