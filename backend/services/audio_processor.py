"""Audio DSP, pitch shifting, expressiveness shaping, concatenation, and multi-format export."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Sequence

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import signal

from backend.config import TARGET_SAMPLE_RATE, TEMP_DIR


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = signal.resample_poly(audio.astype(np.float32), up, down)
    return resampled.astype(np.float32)


def _phase_vocoder_time_stretch(audio: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 256) -> np.ndarray:
    """Phase-locked vocoder time-stretching without changing pitch."""
    if abs(rate - 1.0) < 1e-3 or len(audio) < n_fft * 2:
        return audio
    _, _, stft = signal.stft(audio, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    n_bins, n_frames = stft.shape
    if n_frames < 2:
        return audio

    time_steps = np.arange(0, n_frames - 1, rate, dtype=np.float64)
    phase_acc = np.angle(stft[:, 0]).astype(np.float64)
    omega = 2.0 * np.pi * hop * np.arange(n_bins) / n_fft
    out_stft = np.zeros((n_bins, len(time_steps)), dtype=np.complex64)

    for idx, t in enumerate(time_steps):
        i0 = int(np.floor(t))
        i1 = min(i0 + 1, n_frames - 1)
        alpha = t - i0
        mag = (1.0 - alpha) * np.abs(stft[:, i0]) + alpha * np.abs(stft[:, i1])
        d_phase = np.angle(stft[:, i1]) - np.angle(stft[:, i0]) - omega
        d_phase = (d_phase + np.pi) % (2.0 * np.pi) - np.pi
        phase_acc += omega + d_phase

        # Identity phase-locking around local spectral magnitude peaks to avoid hollow phasiness
        peaks, _ = signal.find_peaks(mag, distance=4)
        if len(peaks) > 0:
            locked_phase = phase_acc.copy()
            src_phase = np.angle(stft[:, i0])
            for p_idx, pk in enumerate(peaks):
                left = 0 if p_idx == 0 else (peaks[p_idx - 1] + pk) // 2 + 1
                right = n_bins if p_idx == len(peaks) - 1 else (pk + peaks[p_idx + 1]) // 2 + 1
                locked_phase[left:right] = phase_acc[pk] + (src_phase[left:right] - src_phase[pk])
            out_stft[:, idx] = mag * np.exp(1j * locked_phase)
        else:
            out_stft[:, idx] = mag * np.exp(1j * phase_acc)

    _, reconstructed = signal.istft(out_stft, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return reconstructed.astype(np.float32)


def shift_pitch(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Shift pitch in semitones while preserving duration."""
    if abs(semitones) < 0.05 or len(audio) < 2048:
        return audio
    factor = 2.0 ** (semitones / 12.0)
    # Time-stretch by factor, then resample back to original length
    stretched = _phase_vocoder_time_stretch(audio, rate=1.0 / factor)
    target_len = len(audio)
    x_old = np.linspace(0.0, 1.0, len(stretched), endpoint=False)
    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
    shifted = np.interp(x_new, x_old, stretched).astype(np.float32)
    return shifted


def apply_expressiveness(
    audio: np.ndarray,
    sr: int,
    pitch_semitones: float = 0.0,
    volume: float = 1.0,
    warmth_db: float = 0.0,
    whisper_amount: float = 0.0,
) -> np.ndarray:
    """Apply pitch, warmth EQ, whispering breathiness, and volume normalization."""
    if len(audio) == 0:
        return audio.astype(np.float32)

    y = audio.astype(np.float32)

    if abs(pitch_semitones) >= 0.05:
        y = shift_pitch(y, sr, pitch_semitones)

    # Subtle zero-phase warmth / brightness tilt (preserves waveform phase)
    if abs(warmth_db) > 0.2 and len(y) > 32:
        sos = signal.butter(2, 1800.0, btype="lowpass", fs=sr, output="sos")
        low = signal.sosfiltfilt(sos, y).astype(np.float32)
        gain = (10.0 ** (warmth_db / 20.0)) - 1.0
        y = y + 0.18 * gain * low

    # Whispering effect: high-pass + modulated aspirated noise envelope
    if whisper_amount > 0.05:
        sos_hp = signal.butter(2, 420.0, btype="highpass", fs=sr, output="sos")
        y_hp = signal.sosfilt(sos_hp, y).astype(np.float32)
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 1.0, size=len(y)).astype(np.float32)
        sos_bp = signal.butter(2, [600.0, 4800.0], btype="bandpass", fs=sr, output="sos")
        breath = signal.sosfilt(sos_bp, noise).astype(np.float32)
        # Envelope follow speech amplitude
        env = np.abs(y)
        win = max(1, int(sr * 0.015))
        kernel = np.ones(win, dtype=np.float32) / win
        env = np.convolve(env, kernel, mode="same")
        breath = breath * env * 2.4
        y = (1.0 - whisper_amount * 0.55) * y_hp + (whisper_amount * 0.55) * breath

    # Peak normalize gently before user volume
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-5:
        y = y / max(peak, 0.95) * 0.88

    y = y * float(volume)
    # Soft tanh limiter to prevent harsh digital clipping
    y = np.tanh(y * 1.05) / np.tanh(1.05)
    return y.astype(np.float32)


def create_pause(duration_s: float, sr: int = TARGET_SAMPLE_RATE, add_breath: bool = False) -> np.ndarray:
    """Create a natural silence or subtle room-tone/breath pause."""
    n = max(1, int(duration_s * sr))
    if not add_breath or duration_s < 0.25:
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(7)
    breath = rng.normal(0.0, 0.0018, size=n).astype(np.float32)
    sos = signal.butter(2, [350.0, 2200.0], btype="bandpass", fs=sr, output="sos")
    breath = signal.sosfilt(sos, breath).astype(np.float32)
    fade = np.hanning(n).astype(np.float32)
    return (breath * fade).astype(np.float32)


def concatenate_chunks(
    chunks: Sequence[tuple[np.ndarray, bool]],
    sr: int = TARGET_SAMPLE_RATE,
    natural_pauses: bool = True,
    pause_factor: float = 1.0,
) -> np.ndarray:
    """Concatenate audio chunks with smooth fade-in/out and natural sentence/paragraph pauses."""
    if not chunks:
        return np.zeros(int(sr * 0.2), dtype=np.float32)

    parts: list[np.ndarray] = []
    fade_len = int(sr * 0.012)

    for idx, (seg, is_para_end) in enumerate(chunks):
        if len(seg) == 0:
            continue
        s = seg.copy().astype(np.float32)
        if len(s) > fade_len * 2:
            s[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            s[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        parts.append(s)

        if idx < len(chunks) - 1 and natural_pauses:
            if is_para_end:
                parts.append(create_pause(0.46 * pause_factor, sr=sr, add_breath=True))
            else:
                parts.append(create_pause(0.20 * pause_factor, sr=sr, add_breath=False))

    if not parts:
        return np.zeros(int(sr * 0.2), dtype=np.float32)
    return np.concatenate(parts).astype(np.float32)


def extract_waveform(audio: np.ndarray, num_bars: int = 120) -> list[float]:
    """Downsample waveform into normalized amplitude bars for UI visualization."""
    if len(audio) == 0:
        return [0.1] * num_bars
    abs_a = np.abs(audio)
    chunks = np.array_split(abs_a, num_bars)
    peaks = [float(np.max(c)) if len(c) else 0.0 for c in chunks]
    max_p = max(peaks) if peaks else 1.0
    if max_p < 1e-6:
        return [0.05] * num_bars
    return [round(max(0.04, min(1.0, p / max_p)), 3) for p in peaks]


def export_audio(
    audio: np.ndarray,
    sr: int,
    output_path: Path,
    fmt: str = "wav",
    quality: str = "high",
) -> Path:
    """Export float32 audio array to WAV, FLAC, OGG, or MP3."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower()

    if fmt == "wav":
        subtype = "PCM_24" if quality == "ultra" else "PCM_16"
        sf.write(str(output_path), audio, sr, format="WAV", subtype=subtype)
        return output_path

    if fmt == "flac":
        sf.write(str(output_path), audio, sr, format="FLAC")
        return output_path

    if fmt == "ogg":
        sf.write(str(output_path), audio, sr, format="OGG", subtype="VORBIS")
        return output_path

    if fmt == "mp3":
        tmp_wav = TEMP_DIR / f"{output_path.stem}_tmp.wav"
        sf.write(str(tmp_wav), audio, sr, format="WAV", subtype="PCM_16")
        bitrate = {"standard": "128k", "high": "192k", "ultra": "320k"}.get(quality, "192k")
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_wav),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(output_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)
        return output_path

    raise ValueError(f"Unsupported audio format: {fmt}")
