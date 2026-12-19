"""FastAPI application entrypoint for the Advanced AI TTS Engine."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIST_DIR
from backend.models.schemas import (
    BatchGenerateRequest,
    ClonedVoiceProfile,
    GenerateRequest,
    HistoryItem,
    JobStatusResponse,
    LanguageInfo,
    PreviewRequest,
    VoiceInfo,
)
from backend.services.emotion_engine import EMOTION_PROFILES
from backend.services.model_manager import model_manager
from backend.services.tts_service import tts_service
from backend.services.voice_cloner import (
    create_cloned_voice_profile,
    delete_cloned_voice,
    list_cloned_voices,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="VoxNeural AI — Advanced Text-to-Speech Engine",
    version="1.0.0",
    description="Local neural multilingual Text-to-Speech engine powered by Kokoro-ONNX and Piper VITS.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    voices = model_manager.list_voices()
    langs = model_manager.list_languages()
    return {
        "status": "ok",
        "voices_installed": len(voices),
        "languages_supported": [l.code for l in langs],
        "engines": sorted({v.engine for v in voices}),
    }


@app.post("/api/tts/generate")
def generate_speech(req: GenerateRequest):
    try:
        if req.background or len(req.text) > 450:
            job = tts_service.start_job(req)
            return {"mode": "async", "job": job.model_dump()}
        item = tts_service.generate_sync(req)
        return {"mode": "sync", "item": item.model_dump()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS generation error: {exc}") from exc


@app.get("/api/tts/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    job = tts_service.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/tts/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    if not tts_service.cancel_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"cancelled": True, "job_id": job_id}


@app.post("/api/tts/preview")
def preview_voice(req: PreviewRequest, background_tasks: BackgroundTasks):
    try:
        out_path, sample_text = tts_service.generate_preview(req)
        background_tasks.add_task(lambda p: p.unlink(missing_ok=True), out_path)
        return FileResponse(
            path=str(out_path),
            media_type="audio/wav",
            filename=f"preview_{req.voice_id.replace(':', '_')}.wav",
            headers={"X-Preview-Text": sample_text.encode("ascii", "ignore").decode("ascii")},
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Preview failed: {exc}") from exc


@app.post("/api/tts/batch", response_model=list[HistoryItem])
def batch_generate(req: BatchGenerateRequest) -> list[HistoryItem]:
    try:
        return tts_service.generate_batch(req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch generation failed: {exc}") from exc


@app.get("/api/tts/voices", response_model=list[VoiceInfo])
def get_voices(language: Optional[str] = Query(default=None)) -> list[VoiceInfo]:
    voices = model_manager.list_voices()
    if language and language != "auto":
        if language == "ary":
            voices = [v for v in voices if v.language in ("ary", "ar")]
        else:
            voices = [v for v in voices if v.language == language]
    return voices


@app.post("/api/tts/voices/{voice_id:path}/favorite")
def toggle_favorite(voice_id: str) -> dict:
    is_fav = model_manager.toggle_favorite(voice_id)
    return {"voice_id": voice_id, "is_favorite": is_fav}


@app.get("/api/tts/languages", response_model=list[LanguageInfo])
def get_languages() -> list[LanguageInfo]:
    return model_manager.list_languages()


@app.get("/api/tts/emotions")
def get_emotions() -> list[dict]:
    return [
        {"id": "auto", "label": "Auto (Context-Aware)"},
        *[
            {
                "id": k,
                "label": k.capitalize(),
                "speed_factor": p.speed_factor,
                "pitch_semitones": p.pitch_semitones,
            }
            for k, p in EMOTION_PROFILES.items()
        ],
    ]


@app.get("/api/tts/history", response_model=list[HistoryItem])
def get_history() -> list[HistoryItem]:
    return tts_service.list_history()


@app.get("/api/tts/audio/{item_id}")
def get_audio(item_id: str, download: bool = Query(default=False)):
    audio_path = tts_service.get_audio_path(item_id)
    if not audio_path or not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    ext = audio_path.suffix.lstrip(".").lower()
    media_types = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "ogg": "audio/ogg",
        "flac": "audio/flac",
    }
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="voxneural_{item_id}.{ext}"'
    return FileResponse(
        path=str(audio_path),
        media_type=media_types.get(ext, "application/octet-stream"),
        headers=headers,
    )


@app.delete("/api/tts/history/{item_id}")
def delete_history(item_id: str) -> dict:
    if not tts_service.delete_history_item(item_id):
        raise HTTPException(status_code=404, detail="History item not found")
    return {"deleted": True, "id": item_id}


@app.get("/api/tts/clone", response_model=list[ClonedVoiceProfile])
def get_cloned_profiles() -> list[ClonedVoiceProfile]:
    return list_cloned_voices()


@app.post("/api/tts/clone", response_model=ClonedVoiceProfile)
async def create_cloned_profile(
    file: UploadFile = File(...),
    name: str = Form(...),
    language: str = Form("en"),
    base_voice_id: str = Form(...),
    consent_confirmed: bool = Form(...),
    consent_owner: str = Form(...),
) -> ClonedVoiceProfile:
    if not consent_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Explicit consent from the voice owner is mandatory for voice cloning.",
        )
    voices = {v.id: v for v in model_manager.list_voices()}
    base_voice = voices.get(base_voice_id)
    if not base_voice or base_voice.is_cloned:
        raise HTTPException(status_code=400, detail="A valid installed non-cloned base_voice_id is required.")

    raw_bytes = await file.read()
    try:
        return create_cloned_voice_profile(
            audio_bytes=raw_bytes,
            filename=file.filename or "reference.wav",
            name=name,
            language=language,
            base_voice_id=base_voice_id,
            base_gender=base_voice.gender,
            consent_confirmed=consent_confirmed,
            consent_owner=consent_owner,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice cloning failed: {exc}") from exc


@app.delete("/api/tts/clone/{profile_id}")
def remove_cloned_profile(profile_id: str) -> dict:
    if not delete_cloned_voice(profile_id):
        raise HTTPException(status_code=404, detail="Cloned voice profile not found")
    return {"deleted": True, "id": profile_id}


if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
