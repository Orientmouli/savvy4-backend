import io
import time

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _synthetic_wav_bytes():
    sr = 22050
    t = np.arange(int(sr * 2.0)) / sr
    y = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_analyze_endpoint_returns_full_shape_without_audd_key():
    # No AUDD_API_TOKEN set in the test environment - song ID should
    # degrade gracefully (found=False + a reason), not crash the request.
    wav = _synthetic_wav_bytes()
    resp = client.post("/analyze", files={"file": ("clip.wav", wav, "audio/wav")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["song"]["found"] is False
    assert "AudD" in body["song"]["debug_reason"]
    assert body["tonic_hz"] > 0
    assert "raga" in body and "name" in body["raga"]
    assert isinstance(body["notes"], list)


def test_job_based_analyze_runs_to_completion():
    wav = _synthetic_wav_bytes()
    create_resp = client.post("/jobs/analyze", files={"file": ("clip.wav", wav, "audio/wav")})
    assert create_resp.status_code == 200
    job_id = create_resp.json()["job_id"]

    status_body = None
    for _ in range(40):
        status_resp = client.get(f"/jobs/analyze/{job_id}")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        if status_body["status"] in ("done", "failed"):
            break
        time.sleep(0.25)

    assert status_body is not None
    assert status_body["status"] == "done", status_body
    assert status_body["result"]["tonic_hz"] > 0


def test_unknown_job_id_returns_404():
    resp = client.get("/jobs/analyze/not-a-real-job-id")
    assert resp.status_code == 404


def test_debug_separate_job_returns_audio():
    wav = _synthetic_wav_bytes()
    create_resp = client.post("/debug/separate", files={"file": ("clip.wav", wav, "audio/wav")})
    assert create_resp.status_code == 200
    job_id = create_resp.json()["job_id"]

    resp = None
    for _ in range(40):
        resp = client.get(f"/debug/separate/{job_id}")
        assert resp.status_code == 200
        if resp.headers.get("content-type") == "audio/wav":
            break
        assert resp.json()["status"] in ("pending", "processing")
        time.sleep(0.25)

    assert resp is not None
    assert resp.headers["content-type"] == "audio/wav"
    assert len(resp.content) > 0


def test_debug_transcribe_job_returns_timing_only():
    wav = _synthetic_wav_bytes()
    create_resp = client.post("/debug/transcribe", files={"file": ("clip.wav", wav, "audio/wav")})
    assert create_resp.status_code == 200
    job_id = create_resp.json()["job_id"]

    body = None
    for _ in range(40):
        status_resp = client.get(f"/debug/transcribe/{job_id}")
        assert status_resp.status_code == 200
        body = status_resp.json()
        if body["status"] in ("done", "failed"):
            break
        time.sleep(0.25)

    assert body is not None
    assert body["status"] == "done", body
    assert isinstance(body["word_start_beats"], list)
    # Whichever words it finds (or none, e.g. without whisper installed
    # locally), the response must never carry the recognized text itself.
    assert "word" not in body and "text" not in body and "words" not in body
