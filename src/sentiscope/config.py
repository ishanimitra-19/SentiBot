"""Paths, model names and environment settings.

Secrets (the X bearer token) are read from the environment or from a `.env`
file in the project root. Nothing here ever writes a secret to disk.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SENTIBOT_HOME") or os.environ.get("SENTISCOPE_HOME")
            or Path(__file__).resolve().parents[2])
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / ".cache"

USER_AGENT = "sentibot/1.0 (academic course project; BC3705 NLP)"

# Local models (downloaded once from Hugging Face, then run offline).
EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"
FINANCE_MODEL = "ProsusAI/finbert"
ZEROSHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
ZEROSHOT_MODEL_FAST = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"

# Pre-election text window from the progress report (Section 3.1).
ELECTION_WINDOW = ("2026-09-01", "2026-11-02")
ELECTION_DAY = "2026-11-03"

NEWS_OUTLETS = {
    "AP News": "apnews.com",
    "CNN": "cnn.com",
    "Fox News": "foxnews.com",
    "NBC News": "nbcnews.com",
    "Reuters": "reuters.com",
}


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (KEY=VALUE per line). Existing env vars win."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def env(name: str, default: str | None = None) -> str | None:
    load_dotenv()
    value = os.environ.get(name, default)
    return value if value else default


for _d in (DATA_DIR, RESULTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
