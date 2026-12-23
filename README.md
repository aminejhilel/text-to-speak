# VoxNeural AI — Advanced Neural Text-to-Speech Studio
------

A modular, local-first AI Text-to-Speech (TTS) system combining **Kokoro-82M (ONNX)** and **Piper VITS** neural speech engines with intelligent multilingual preprocessing, Moroccan Darija (Arabic & Arabizi) support, 12 emotion & expressiveness presets, consent-gated voice cloning, and a modern React + TypeScript + Tailwind CSS studio interface.

## Architecture

- **Backend (`backend/`)**: FastAPI + Uvicorn with non-blocking `ThreadPoolExecutor` background job queue, progress tracking, cancellation, and automatic temporary file cleanup.
- **Neural TTS Engines (`models/`)**:
  - **Kokoro-82M ONNX (`kokoro-v1.0.int8.onnx`)**: Ultra-natural English (US/UK), French, and Spanish voices.
  - **Piper VITS (`models/piper/*.onnx`)**: Fast offline neural voices for Arabic (`ar_JO-kareem-medium`), German (`de_DE-thorsten-high`, `de_DE-kerstin-low`), French (`fr_FR-tom-medium`, `fr_FR-siwis-medium`), Spanish (`es_ES-davefx-medium`), and English (`en_US-lessac-medium`, `en_US-ryan-medium`).
- **Text Processing (`backend/services/text_processor.py`)**: Automatic language detection (`en`, `fr`, `es`, `de`, `ar`, `ary`), Moroccan Darija Arabizi-to-Arabic transliteration, number/date/time/abbreviation normalization, and paragraph/sentence chunking.
- **Emotion & DSP (`backend/services/emotion_engine.py`, `backend/services/audio_processor.py`)**: Context-aware emotion detection, 12 expression presets, phase-vocoder pitch shifting, whispering breathiness synthesis, natural inter-sentence/paragraph pauses, and WAV/MP3/OGG/FLAC export.
- **Voice Cloning (`backend/services/voice_cloner.py`)**: Consent-gated acoustic profile extraction (F0, spectral brightness) and neural voice adaptation, clearly badged as `Cloned`.
- **Frontend (`frontend/`)**: React 18 + Vite + TypeScript + Tailwind CSS v4 with interactive waveform player, seekable timeline, playback speed controls, searchable voice library, history manager, batch mode, and voice cloning lab.

## Quick Start

### 1. Download Models (if not already present)
```powershell
.\.venv\Scripts\python.exe scripts\download_models.py
```

### 2. Run the Full Application (Backend + Built Frontend on Port 8000)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Then open **http://127.0.0.1:8000** in your browser.

### 3. Development Mode (Optional Hot Reload)
Terminal 1 (Backend):
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```
Terminal 2 (Frontend):
```powershell
cd frontend
npm run dev
```

### 4. Run End-to-End QA Suite
```powershell
.\.venv\Scripts\python.exe scripts\qa_test.py
```
