"""Application configuration and directory layout."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
KOKORO_DIR = MODELS_DIR / "kokoro"
PIPER_DIR = MODELS_DIR / "piper"
MMS_ARA_DIR = MODELS_DIR / "mms-tts-ara"

STORAGE_DIR = BASE_DIR / "storage"
AUDIO_DIR = STORAGE_DIR / "audio"
VOICES_DIR = STORAGE_DIR / "voices"
TEMP_DIR = STORAGE_DIR / "temp"
HISTORY_FILE = STORAGE_DIR / "history.json"
FAVORITES_FILE = STORAGE_DIR / "favorites.json"

FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

for _d in (MODELS_DIR, KOKORO_DIR, PIPER_DIR, STORAGE_DIR, AUDIO_DIR, VOICES_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TARGET_SAMPLE_RATE = 24000
MAX_TEXT_LENGTH = 50000
MAX_CHUNK_CHARS = 320
