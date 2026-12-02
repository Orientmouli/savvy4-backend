import os

AUDD_API_TOKEN = os.environ.get("AUDD_API_TOKEN", "")
AUDD_RECOGNIZE_URL = "https://api.audd.io/recognize"

# Max clip length we actually analyze, even if a longer file is uploaded.
# Covers the quick 12-15s identify-only recording as well as a full-song
# capture (most film songs run under 5 minutes).
MAX_CLIP_SECONDS = 300

# Default tala cycle length used purely for *display grouping* of the
# swara sheet (how many beats per printed line/cycle). This is NOT full
# tala (anga) classification - see README "Known limitations".
DEFAULT_BEATS_PER_CYCLE = 8

# Minimum duration (seconds) for a pitch run to count as its own note,
# rather than being merged into its neighbour. Filters out single-frame
# pitch-tracker jitter.
MIN_NOTE_SECONDS = 0.08
