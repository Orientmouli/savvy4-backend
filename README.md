# Savvy4 backend — Carnatic swara/raga analysis service

Replaces SAVVY3's on-device pitch tracker. Takes a 10-15s audio clip,
returns song ID + a raga-aware Carnatic swara transcription with real
rhythm, instead of a chromatic letter-soup from the full mix.

## Pipeline (`app/audio/pipeline.py`)

1. **Song ID** (`app/network/audd.py`) — AudD.io, same service/key SAVVY3 used, now called server-side.
2. **Melody isolation** (`app/audio/separation.py`) — Demucs (htdemucs, vocals stem) pulls the lead line out of the full mix. This is the single biggest fix over SAVVY3, which ran pitch tracking on the untouched mix.
3. **Pitch tracking** (`app/audio/pitch.py`) — librosa pYIN on the isolated melody (a real monophonic pitch tracker, not raw autocorrelation).
4. **Beat/tempo tracking** (`app/audio/beat.py`) — gives every note a duration in beats.
5. **Tonic detection** (`app/audio/tonic.py`) — weighted by *held, stable* pitch runs rather than raw frame-count, so a brief passing tone doesn't outweigh the actual Sa.
6. **Note segmentation** (`app/audio/swara.py`) — groups the pitch track into discrete notes, filtering single-frame jitter.
7. **Raga identification** (`app/raga/match.py`, `app/raga/ragas.py`, `app/raga/lookup.py`) — matches the note-usage profile against a curated raga note-set database; if the song was identified by AudD *and* a curated title→raga lookup entry exists *and* it's broadly consistent with what was actually played, that's preferred over the DSP guess.
8. **Final swara naming** — notes get snapped to the identified raga's actual notes (not left floating chromatically), under that raga's own conventional names for each scale position.

## API

`POST /analyze` — multipart file upload (the recorded/uploaded clip) → `AnalyzeResponse` JSON (see `app/schema.py`): song info, raga name/confidence/source, tonic Hz + a human tuning hint ("close to D3"), tempo, and the note list (`swara`, `octave`, `start_beat`, `duration_beats`).

`GET /health` — liveness check.

## Local development

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

**Demucs is deliberately not required for local dev/tests.** It pulls in
PyTorch (large, slow to install) and is only truly needed for real,
polyphonic cinema-song mixes. `tests/test_pipeline_synthetic.py` runs the
whole pipeline end-to-end on a synthesized, already-monophonic clip, so
the rest of the chain (pitch/beat/tonic/raga) is verified without it.
Without Demucs installed, `separation.py` falls back to a crude band-pass
filter — fine for clean/solo clips, **not** a substitute for real source
separation on a full film-song mix.

To run with your own AudD key locally: copy `.env.example` to `.env`,
fill in `AUDD_API_TOKEN`, and `export`/`$env:` it before running uvicorn
(or use `python-dotenv` / your platform's env-var mechanism — not wired
up automatically, kept simple on purpose).

## Deploying (Render, Docker)

This repo includes a `Dockerfile`; Render builds and runs it directly, no extra config needed.

1. Push this `savvy4-backend` folder to its own GitHub repo (or a subfolder of one, setting Render's "Root Directory" to it).
2. In the Render dashboard: **New → Web Service**, connect the repo, choose **Docker** as the environment (it auto-detects the `Dockerfile`).
3. Instance type: **Standard** (2GB RAM) or higher — Demucs/PyTorch need real memory; the free/starter tier will OOM.
4. Add environment variable `AUDD_API_TOKEN` (the existing SAVVY3 key, or a fresh one from audd.io) in the service's **Environment** tab.
5. Deploy. Render gives you a public HTTPS URL (`https://<name>.onrender.com`) — that's what the Android app's base URL points to.
6. Sanity check: `curl https://<name>.onrender.com/health` → `{"status":"ok"}`.

First request after an idle period will be slow (model loading); that's expected on a single-instance deploy and not something to "fix" unless you later add a scheduled keep-alive ping.

## Known limitations (stated plainly, not hidden)

- **12-TET approximation.** Swara positions are matched by semitone (12-tone equal temperament), not just-intonation ratios. Real Carnatic gamaka/microtonal nuance isn't modeled — fine for "which swara is this," not a substitute for ear-training on ornamentation.
- **Raga note-set DB is a curated starting set** (`app/raga/ragas.py`), not all 72 melakarta + janya ragas. Easy to extend — each entry is just a semitone→label dict.
- **The curated song→raga lookup (`app/raga/lookup.py`) is seed data, not verified fact.** Treat every entry as "commonly cited, needs a knowledgeable human to confirm" until checked. Expand it as you confirm songs.
- **No tala (anga) classification** — notes are grouped into fixed-size beat cycles (`DEFAULT_BEATS_PER_CYCLE`, default 8) purely for readable layout, not an automatic Adi/Rupaka/etc. classification.
- **Dense, heavily-produced mixes are still the hard case.** Demucs helps a lot over no separation at all, but a thickly orchestrated film arrangement will still be harder to transcribe cleanly than a solo voice/instrument clip.
