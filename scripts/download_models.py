"""Download and warm up the configured models so the first container start is fast.

Usage:  python scripts/download_models.py        (uses .env / environment settings)
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.services.stt_engine import STTEngine  # noqa: E402
from app.services.tts_engine import create_tts_engine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

settings = get_settings()
if settings.enable_stt:
    STTEngine(settings).load()
if settings.enable_tts:
    create_tts_engine(settings).load()
print("Models downloaded.")
