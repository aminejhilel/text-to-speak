"""Download and verify local neural TTS models (Kokoro-ONNX + Piper VITS)."""

from __future__ import annotations

import os
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
KOKORO_DIR = MODELS_DIR / "kokoro"
PIPER_DIR = MODELS_DIR / "piper"

KOKORO_FILES = {
    "kokoro-v1.0.int8.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

PIPER_VOICES = [
    # Arabic (Modern Standard Arabic + Darija base)
    "ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx",
    "ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx.json",
    # German
    "de/de_DE/thorsten/high/de_DE-thorsten-high.onnx",
    "de/de_DE/thorsten/high/de_DE-thorsten-high.onnx.json",
    "de/de_DE/kerstin/low/de_DE-kerstin-low.onnx",
    "de/de_DE/kerstin/low/de_DE-kerstin-low.onnx.json",
    # French
    "fr/fr_FR/tom/medium/fr_FR-tom-medium.onnx",
    "fr/fr_FR/tom/medium/fr_FR-tom-medium.onnx.json",
    "fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx",
    "fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx.json",
    # Spanish
    "es/es_ES/davefx/medium/es_ES-davefx-medium.onnx",
    "es/es_ES/davefx/medium/es_ES-davefx-medium.onnx.json",
    # English
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    "en/en_US/ryan/medium/en_US-ryan-medium.onnx",
    "en/en_US/ryan/medium/en_US-ryan-medium.onnx.json",
]


def download_file(client: httpx.Client, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size // 1024} KB)")
        return
    print(f"[DOWN] {dest.name} <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
    os.replace(tmp, dest)
    print(f"[ OK ] {dest.name} ({dest.stat().st_size // 1024} KB)")


def main() -> None:
    timeout = httpx.Timeout(300.0, connect=30.0)
    with httpx.Client(timeout=timeout) as client:
        for fname, url in KOKORO_FILES.items():
            download_file(client, url, KOKORO_DIR / fname)
        for rel in PIPER_VOICES:
            fname = Path(rel).name
            download_file(client, f"{PIPER_BASE}/{rel}", PIPER_DIR / fname)

    mms_dir = MODELS_DIR / "mms-tts-ara"
    if not (mms_dir / "config.json").exists():
        print("[DOWN] facebook/mms-tts-ara -> models/mms-tts-ara")
        from transformers import AutoTokenizer, VitsModel

        AutoTokenizer.from_pretrained("facebook/mms-tts-ara").save_pretrained(str(mms_dir))
        VitsModel.from_pretrained("facebook/mms-tts-ara").save_pretrained(str(mms_dir))
        print("[ OK ] facebook/mms-tts-ara saved")
    else:
        print("[SKIP] models/mms-tts-ara already exists")

    print("\nAll Kokoro, Piper, and MMS models downloaded successfully.")


if __name__ == "__main__":
    main()
