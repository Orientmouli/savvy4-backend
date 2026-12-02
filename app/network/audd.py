"""Song identification via AudD.io (same service/key SAVVY3 used, now
called server-side so the API key never ships inside the APK)."""

from dataclasses import dataclass

import requests

from app.config import AUDD_API_TOKEN, AUDD_RECOGNIZE_URL


@dataclass
class SongResult:
    found: bool
    title: str = ""
    artist: str = ""
    album: str = ""
    debug_reason: str = ""


def identify_song(file_path: str) -> SongResult:
    if not AUDD_API_TOKEN:
        return SongResult(found=False, debug_reason="No AudD API key configured on the server.")

    try:
        with open(file_path, "rb") as f:
            response = requests.post(
                AUDD_RECOGNIZE_URL,
                data={"api_token": AUDD_API_TOKEN, "return": "apple_music,spotify"},
                files={"file": f},
                timeout=30,
            )
    except requests.RequestException as e:
        return SongResult(found=False, debug_reason=f"Network error contacting AudD: {e}")

    if response.status_code != 200:
        return SongResult(found=False, debug_reason=f"AudD server error (HTTP {response.status_code}).")

    body = response.json()
    if body.get("status") == "success" and body.get("result"):
        result = body["result"]
        return SongResult(
            found=True,
            title=result.get("title", ""),
            artist=result.get("artist", ""),
            album=result.get("album", ""),
        )
    if body.get("status") == "success":
        return SongResult(found=False, debug_reason="Connected to AudD, but this clip isn't in its database.")

    error = body.get("error") or {}
    detail = error.get("error_message") or body.get("status", "unknown")
    return SongResult(found=False, debug_reason=f"AudD returned an error: {detail}")
