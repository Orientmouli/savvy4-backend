from pydantic import BaseModel


class NoteOut(BaseModel):
    swara: str
    octave: int
    start_beat: float
    duration_beats: float


class SongOut(BaseModel):
    found: bool
    title: str = ""
    artist: str = ""
    album: str = ""
    debug_reason: str = ""


class RagaOut(BaseModel):
    name: str
    confidence: float
    source: str  # "lookup" | "dsp" | "unknown"
    arohana: str = ""
    avarohana: str = ""


class AnalyzeResponse(BaseModel):
    song: SongOut
    raga: RagaOut
    tonic_hz: float
    tonic_note_hint: str  # e.g. "close to D3" - a tuning reference for the Veena's Sa string
    tempo_bpm: float
    beats_per_cycle: int
    notes: list[NoteOut]
    warnings: list[str] = []


class JobCreatedOut(BaseModel):
    job_id: str


class JobStatusOut(BaseModel):
    status: str  # "pending" | "processing" | "done" | "failed"
    result: AnalyzeResponse | None = None
    error: str | None = None
