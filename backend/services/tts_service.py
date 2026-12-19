"""Core TTS orchestration service: jobs, cancellation, chunked generation, history, and batching."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from backend.config import AUDIO_DIR, HISTORY_FILE, TARGET_SAMPLE_RATE, TEMP_DIR
from backend.models.schemas import (
    BatchGenerateRequest,
    GenerateRequest,
    HistoryItem,
    JobStatusResponse,
    PreviewRequest,
)
from backend.services.audio_processor import (
    apply_expressiveness,
    concatenate_chunks,
    export_audio,
    extract_waveform,
)
from backend.services.emotion_engine import detect_emotion
from backend.services.model_manager import model_manager
from backend.services.text_processor import detect_language, normalize_text, segment_text

logger = logging.getLogger("tts_service")

_PREVIEW_SAMPLES = {
    "en": "Hello! This is a preview of my neural voice, speaking naturally with clear intonation.",
    "fr": "Bonjour ! Ceci est un aperçu de ma voix neurale, avec une intonation naturelle et fluide.",
    "es": "¡Hola! Esta es una vista previa de mi voz neuronal, con una entonación clara y natural.",
    "de": "Hallo! Dies ist eine Vorschau meiner neuronalen Stimme mit natürlicher Betonung.",
    "ar": "مرحباً! هذا نموذج صوتي تجريبي يوضح جودة النطق الطبيعي باللغة العربية.",
    "ary": "سَلام عَلَيكُم! هادا نَموذَج صَوتي بْالدّارجة المَغْرِبية، كُلْشي مَزيان وْهانية.",
}


class _JobRecord:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.status: str = "queued"
        self.progress: float = 0.0
        self.message: str = "Queued"
        self.current_chunk: int = 0
        self.total_chunks: int = 0
        self.result: Optional[HistoryItem] = None
        self.error: Optional[str] = None
        self.cancel_event = threading.Event()


class TTSService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, _JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-worker")
        self._cleanup_temp_dir()

    def _cleanup_temp_dir(self) -> None:
        if TEMP_DIR.exists():
            for f in TEMP_DIR.iterdir():
                if f.is_file():
                    f.unlink(missing_ok=True)

    def _load_history(self) -> list[HistoryItem]:
        if not HISTORY_FILE.exists():
            return []
        try:
            raw = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            return [HistoryItem.model_validate(item) for item in raw]
        except Exception:
            return []

    def _save_history(self, items: list[HistoryItem]) -> None:
        HISTORY_FILE.write_text(
            json.dumps([item.model_dump() for item in items[:200]], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_history(self) -> list[HistoryItem]:
        with self._lock:
            return self._load_history()

    def get_history_item(self, item_id: str) -> Optional[HistoryItem]:
        with self._lock:
            for item in self._load_history():
                if item.id == item_id:
                    return item
            return None

    def delete_history_item(self, item_id: str) -> bool:
        with self._lock:
            items = self._load_history()
            kept: list[HistoryItem] = []
            deleted = False
            for item in items:
                if item.id == item_id:
                    deleted = True
                    audio_path = AUDIO_DIR / f"{item.id}.{item.format}"
                    audio_path.unlink(missing_ok=True)
                else:
                    kept.append(item)
            if deleted:
                self._save_history(kept)
            return deleted

    def get_audio_path(self, item_id: str) -> Optional[Path]:
        item = self.get_history_item(item_id)
        if item:
            p = AUDIO_DIR / f"{item.id}.{item.format}"
            if p.exists():
                return p
        for ext in ("wav", "mp3", "ogg", "flac"):
            p = AUDIO_DIR / f"{item_id}.{ext}"
            if p.exists():
                return p
        return None

    def _run_synthesis(self, req: GenerateRequest, job: Optional[_JobRecord] = None) -> HistoryItem:
        t_start = time.perf_counter()
        detected_lang = detect_language(req.text, req.language)
        emo_profile = detect_emotion(req.text, req.emotion)

        processed_text = normalize_text(req.text, detected_lang) if req.normalize_text else req.text.strip()
        chunks = segment_text(processed_text, detected_lang)
        if not chunks:
            raise ValueError("No speakable text found after preprocessing.")

        voice_id = model_manager.resolve_voice_id(req.voice_id, detected_lang)
        voices = {v.id: v for v in model_manager.list_voices()}
        voice_info = voices.get(voice_id)
        voice_name = voice_info.name if voice_info else voice_id
        engine_name = voice_info.engine if voice_info else "unknown"
        is_cloned = voice_info.is_cloned if voice_info else False

        effective_speed = float(np.clip(req.speed * emo_profile.speed_factor, 0.5, 2.0))
        effective_pitch = float(np.clip(req.pitch + emo_profile.pitch_semitones, -7.0, 7.0))
        effective_volume = float(np.clip(req.volume * emo_profile.energy_gain, 0.2, 2.0))

        if job:
            job.status = "processing"
            job.total_chunks = len(chunks)
            job.message = f"Synthesizing {len(chunks)} chunk(s) with {voice_name}..."

        audio_segments: list[tuple[np.ndarray, bool]] = []
        extra_pitch = 0.0
        extra_warmth = 0.0

        for idx, chunk in enumerate(chunks):
            if job and job.cancel_event.is_set():
                job.status = "cancelled"
                job.message = "Generation cancelled by user"
                raise RuntimeError("Generation cancelled")

            seg, sr, c_pitch, c_warmth = model_manager.synthesize_chunk(
                voice_id=voice_id,
                text=chunk.text,
                lang=detected_lang,
                speed=effective_speed,
            )
            extra_pitch = c_pitch
            extra_warmth = c_warmth
            audio_segments.append((seg, chunk.paragraph_end))

            if job:
                job.current_chunk = idx + 1
                job.progress = round(((idx + 1) / len(chunks)) * 85.0, 1)
                job.message = f"Synthesized chunk {idx + 1}/{len(chunks)}"

        if job and job.cancel_event.is_set():
            job.status = "cancelled"
            raise RuntimeError("Generation cancelled")

        combined = concatenate_chunks(
            audio_segments,
            sr=TARGET_SAMPLE_RATE,
            natural_pauses=req.natural_pauses,
            pause_factor=emo_profile.pause_factor,
        )

        final_audio = apply_expressiveness(
            combined,
            sr=TARGET_SAMPLE_RATE,
            pitch_semitones=effective_pitch + extra_pitch,
            volume=effective_volume,
            warmth_db=emo_profile.warmth_db + extra_warmth,
            whisper_amount=emo_profile.whisper_amount,
        )

        if job:
            job.progress = 93.0
            job.message = f"Encoding {req.format.upper()} audio..."

        item_id = uuid.uuid4().hex[:12]
        out_path = AUDIO_DIR / f"{item_id}.{req.format}"
        export_audio(final_audio, TARGET_SAMPLE_RATE, out_path, fmt=req.format, quality=req.quality)

        duration_s = round(len(final_audio) / TARGET_SAMPLE_RATE, 2)
        waveform = extract_waveform(final_audio, num_bars=120)
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        preview = req.text.strip().replace("\n", " ")
        if len(preview) > 110:
            preview = preview[:107] + "..."

        item = HistoryItem(
            id=item_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            text_preview=preview,
            full_text=req.text,
            detected_language=detected_lang,
            requested_language=req.language,
            detected_emotion=emo_profile.name,
            requested_emotion=req.emotion,
            voice_id=voice_id,
            voice_name=voice_name,
            engine=engine_name,
            is_cloned=is_cloned,
            format=req.format,
            quality=req.quality,
            duration_seconds=duration_s,
            sample_rate=TARGET_SAMPLE_RATE,
            file_size_bytes=out_path.stat().st_size,
            speed=req.speed,
            pitch=req.pitch,
            volume=req.volume,
            audio_url=f"/api/tts/audio/{item_id}",
            waveform=waveform,
            chunks_count=len(chunks),
            generation_time_ms=elapsed_ms,
        )

        with self._lock:
            history = self._load_history()
            history.insert(0, item)
            self._save_history(history)

        if job:
            job.progress = 100.0
            job.status = "completed"
            job.message = "Completed"
            job.result = item

        return item

    def generate_sync(self, req: GenerateRequest) -> HistoryItem:
        return self._run_synthesis(req, job=None)

    def start_job(self, req: GenerateRequest) -> JobStatusResponse:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        rec = _JobRecord(job_id)
        with self._lock:
            self._jobs[job_id] = rec

        def _worker() -> None:
            try:
                self._run_synthesis(req, job=rec)
            except Exception as exc:
                if rec.status != "cancelled":
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.message = f"Failed: {exc}"
                    logger.exception("TTS job %s failed", job_id)

        self._executor.submit(_worker)
        return self.get_job_status(job_id)  # type: ignore[return-value]

    def get_job_status(self, job_id: str) -> Optional[JobStatusResponse]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return None
            return JobStatusResponse(
                job_id=rec.job_id,
                status=rec.status,  # type: ignore[arg-type]
                progress=rec.progress,
                message=rec.message,
                current_chunk=rec.current_chunk,
                total_chunks=rec.total_chunks,
                result=rec.result,
                error=rec.error,
            )

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return False
            rec.cancel_event.set()
            if rec.status in ("queued", "processing"):
                rec.status = "cancelled"
                rec.message = "Cancellation requested"
            return True

    def generate_preview(self, req: PreviewRequest) -> tuple[Path, str]:
        voices = {v.id: v for v in model_manager.list_voices()}
        v_info = voices.get(req.voice_id)
        if not v_info:
            raise ValueError(f"Voice '{req.voice_id}' is not installed.")
        lang = req.language if (req.language and req.language != "auto") else v_info.language
        sample_text = req.text or _PREVIEW_SAMPLES.get(lang, _PREVIEW_SAMPLES["en"])
        processed = normalize_text(sample_text, lang)
        audio, sr, c_pitch, c_warmth = model_manager.synthesize_chunk(
            voice_id=req.voice_id,
            text=processed,
            lang=lang,
            speed=1.0,
        )
        final = apply_expressiveness(audio, sr, pitch_semitones=c_pitch, warmth_db=c_warmth)
        out_path = TEMP_DIR / f"preview_{uuid.uuid4().hex[:8]}.wav"
        export_audio(final, sr, out_path, fmt="wav", quality="standard")
        return out_path, sample_text

    def generate_batch(self, req: BatchGenerateRequest) -> list[HistoryItem]:
        results: list[HistoryItem] = []
        for item in req.items:
            sub_req = GenerateRequest(
                text=item.text,
                language=req.language,
                voice_id=req.voice_id,
                speed=req.speed,
                pitch=req.pitch,
                volume=req.volume,
                emotion=req.emotion,
                format=req.format,
                quality=req.quality,
                normalize_text=req.normalize_text,
                natural_pauses=req.natural_pauses,
            )
            results.append(self.generate_sync(sub_req))
        return results


tts_service = TTSService()
