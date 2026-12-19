"""Consent-gated Voice Cloning & Acoustic Profile Adaptation Module."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import signal

from backend.config import TEMP_DIR, VOICES_DIR
from backend.models.schemas import ClonedVoiceProfile


def _load_audio_any(file_path: Path, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/OGG/MP3 into mono float32 array."""
    try:
        data, sr = sf.read(str(file_path), dtype="float32")
    except Exception:
        tmp_wav = TEMP_DIR / f"decode_{uuid.uuid4().hex[:8]}.wav"
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(file_path), "-ac", "1", "-ar", str(target_sr), str(tmp_wav)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            data, sr = sf.read(str(tmp_wav), dtype="float32")
        finally:
            tmp_wav.unlink(missing_ok=True)

    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != target_sr and len(data) > 0:
        num = int(len(data) * target_sr / sr)
        data = signal.resample(data, num).astype(np.float32)
        sr = target_sr
    return data.astype(np.float32), sr


def _estimate_f0(audio: np.ndarray, sr: int) -> float:
    """Estimate median fundamental frequency (Hz) from voiced frames."""
    frame_len = int(sr * 0.04)
    hop = int(sr * 0.02)
    f0s: list[float] = []
    min_lag = max(1, int(sr / 340.0))
    max_lag = max(min_lag + 1, int(sr / 65.0))

    rms_all = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    threshold = max(1e-4, rms_all * 0.35)

    for start in range(0, max(0, len(audio) - frame_len), hop):
        frame = audio[start : start + frame_len]
        if float(np.sqrt(np.mean(frame ** 2))) < threshold:
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        if corr[0] <= 1e-8:
            continue
        corr = corr / corr[0]
        seg = corr[min_lag:max_lag]
        if len(seg) == 0:
            continue
        peak_idx = int(np.argmax(seg))
        if seg[peak_idx] > 0.38:
            lag = min_lag + peak_idx
            f0s.append(sr / lag)

    if not f0s:
        return 155.0
    return float(np.median(f0s))


def _estimate_brightness(audio: np.ndarray, sr: int) -> float:
    """Estimate spectral centroid in Hz."""
    if len(audio) < 1024:
        return 1800.0
    freqs, psd = signal.welch(audio, fs=sr, nperseg=min(2048, len(audio)))
    total = float(np.sum(psd))
    if total <= 1e-12:
        return 1800.0
    return float(np.sum(freqs * psd) / total)


def create_cloned_voice_profile(
    audio_bytes: bytes,
    filename: str,
    name: str,
    language: str,
    base_voice_id: str,
    base_gender: str,
    consent_confirmed: bool,
    consent_owner: str,
) -> ClonedVoiceProfile:
    """Validate explicit consent, analyze reference audio, and store a cloned voice profile."""
    if not consent_confirmed:
        raise ValueError("Explicit consent from the voice owner is required before creating a voice profile.")
    if not consent_owner or not consent_owner.strip():
        raise ValueError("Voice owner name/attestation is required for authorized voice cloning.")

    profile_id = f"cloned_{uuid.uuid4().hex[:10]}"
    profile_dir = VOICES_DIR / profile_id
    profile_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(filename).suffix.lower() or ".wav"
    raw_path = profile_dir / f"reference{ext}"
    raw_path.write_bytes(audio_bytes)

    audio, sr = _load_audio_any(raw_path, target_sr=24000)
    duration_s = float(len(audio) / sr) if sr else 0.0
    if duration_s < 1.5:
        raw_path.unlink(missing_ok=True)
        profile_dir.rmdir()
        raise ValueError("Reference audio must be at least 1.5 seconds long for acoustic analysis.")

    # Trim silence for clean analysis
    env = np.abs(audio)
    active = audio[env > (np.max(env) * 0.06)] if np.max(env) > 0 else audio
    if len(active) < sr * 0.5:
        active = audio

    f0_hz = _estimate_f0(active, sr)
    centroid_hz = _estimate_brightness(active, sr)

    base_nominal_f0 = 122.0 if base_gender == "male" else 205.0
    semitones = 12.0 * np.log2(max(60.0, f0_hz) / base_nominal_f0)
    semitones = float(np.clip(semitones, -5.0, 5.0))

    # Map spectral centroid (1000..3200 Hz) to subtle warmth/brightness dB (-2.5..+2.5)
    timbre_db = float(np.clip((1900.0 - centroid_hz) / 500.0, -2.5, 2.5))

    detected_gender = "male" if f0_hz < 162.0 else "female"

    profile = ClonedVoiceProfile(
        id=profile_id,
        name=name.strip(),
        language=language,
        accent="Cloned Reference",
        gender=detected_gender,
        base_voice_id=base_voice_id,
        consent_confirmed=True,
        consent_owner=consent_owner.strip(),
        created_at=datetime.now(timezone.utc).isoformat(),
        reference_duration_s=round(duration_s, 2),
        estimated_f0_hz=round(f0_hz, 1),
        pitch_shift_semitones=round(semitones, 2),
        timbre_brightness=round(timbre_db, 2),
        speaking_rate_factor=1.0,
        is_cloned=True,
    )

    (profile_dir / "profile.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return profile


def list_cloned_voices() -> list[ClonedVoiceProfile]:
    profiles: list[ClonedVoiceProfile] = []
    if not VOICES_DIR.exists():
        return profiles
    for sub in sorted(VOICES_DIR.iterdir()):
        pfile = sub / "profile.json"
        if pfile.exists():
            try:
                profiles.append(ClonedVoiceProfile.model_validate_json(pfile.read_text(encoding="utf-8")))
            except Exception:
                continue
    return profiles


def get_cloned_voice(profile_id: str) -> Optional[ClonedVoiceProfile]:
    pfile = VOICES_DIR / profile_id / "profile.json"
    if not pfile.exists():
        return None
    try:
        return ClonedVoiceProfile.model_validate_json(pfile.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_cloned_voice(profile_id: str) -> bool:
    pdir = VOICES_DIR / profile_id
    if not pdir.exists():
        return False
    for f in pdir.iterdir():
        f.unlink(missing_ok=True)
    pdir.rmdir()
    return True
