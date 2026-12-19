"""Pydantic schemas for the TTS API."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

LanguageCode = Literal["auto", "en", "fr", "es", "de", "ar", "ary"]
AudioFormat = Literal["wav", "mp3", "ogg", "flac"]
AudioQuality = Literal["standard", "high", "ultra"]
EmotionPreset = Literal[
    "auto",
    "neutral",
    "happy",
    "sad",
    "angry",
    "calm",
    "excited",
    "professional",
    "friendly",
    "narrator",
    "storytelling",
    "motivational",
    "whispering",
]


class VoiceInfo(BaseModel):
    id: str
    name: str
    engine: Literal["kokoro", "piper", "mms", "cloned"]
    language: str
    language_name: str
    accent: str
    gender: Literal["male", "female", "neutral"]
    style: str
    characteristics: list[str] = Field(default_factory=list)
    supported_emotions: list[str] = Field(default_factory=list)
    is_cloned: bool = False
    is_favorite: bool = False
    consent_owner: Optional[str] = None
    sample_rate: int = 24000
    installed: bool = True


class LanguageInfo(BaseModel):
    code: str
    name: str
    native_name: str
    voice_count: int
    engines: list[str]
    notes: str = ""


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    language: LanguageCode = "auto"
    voice_id: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-6.0, le=6.0)
    volume: float = Field(default=1.0, ge=0.2, le=2.0)
    emotion: EmotionPreset = "auto"
    format: AudioFormat = "wav"
    quality: AudioQuality = "high"
    normalize_text: bool = True
    natural_pauses: bool = True
    background: bool = False


class PreviewRequest(BaseModel):
    voice_id: str
    text: Optional[str] = None
    language: Optional[LanguageCode] = None


class BatchItem(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=1, max_length=20000)


class BatchGenerateRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=20)
    language: LanguageCode = "auto"
    voice_id: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-6.0, le=6.0)
    volume: float = Field(default=1.0, ge=0.2, le=2.0)
    emotion: EmotionPreset = "auto"
    format: AudioFormat = "wav"
    quality: AudioQuality = "high"
    normalize_text: bool = True
    natural_pauses: bool = True


class HistoryItem(BaseModel):
    id: str
    created_at: str
    text_preview: str
    full_text: str
    detected_language: str
    requested_language: str
    detected_emotion: str
    requested_emotion: str
    voice_id: str
    voice_name: str
    engine: str
    is_cloned: bool = False
    format: str
    quality: str
    duration_seconds: float
    sample_rate: int
    file_size_bytes: int
    speed: float
    pitch: float
    volume: float
    audio_url: str
    waveform: list[float] = Field(default_factory=list)
    chunks_count: int = 1
    generation_time_ms: int = 0


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed", "cancelled"]
    progress: float = 0.0
    message: str = ""
    current_chunk: int = 0
    total_chunks: int = 0
    result: Optional[HistoryItem] = None
    error: Optional[str] = None


class ClonedVoiceProfile(BaseModel):
    id: str
    name: str
    language: str
    accent: str
    gender: Literal["male", "female", "neutral"]
    base_voice_id: str
    consent_confirmed: bool
    consent_owner: str
    created_at: str
    reference_duration_s: float
    estimated_f0_hz: float
    pitch_shift_semitones: float
    timbre_brightness: float
    speaking_rate_factor: float
    is_cloned: bool = True
