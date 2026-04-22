import os
from dotenv import load_dotenv

# Load variables from .env file into the environment (safe to call even if
# .env does not exist — it simply does nothing in that case).
load_dotenv()

# ── Gemini LLM ───────────────────────────────────────────────────────────────
GEMINI_API_KEY    = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL_NAME = "gemini-3-flash"

# ── Risk thresholds (must match predictor.py) ─────────────────────────────────
RISK_THRESHOLD_LOW  = 0.35
RISK_THRESHOLD_HIGH = 0.65

# ── Feedback loop ─────────────────────────────────────────────────────────────
MAX_REPAIR_ITERATIONS = 3
REPAIR_TARGET_SCORE   = 0.35   # loop exits when score falls below this

# ── Storage paths ─────────────────────────────────────────────────────────────
DB_PATH          = "data/context_db/context_memory.db"
FAISS_INDEX_PATH = "data/context_db/faiss_index/prompts.index"
FAISS_META_PATH  = "data/context_db/faiss_index/prompts_meta.json"
FAISS_TOP_K      = 3
