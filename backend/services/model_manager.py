"""Model manager: discovers installed Kokoro & Piper models, caches instances, and runs neural synthesis."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from kokoro_onnx import Kokoro
from piper.config import SynthesisConfig
from piper.voice import PiperVoice

from backend.config import FAVORITES_FILE, KOKORO_DIR, MMS_ARA_DIR, PIPER_DIR, TARGET_SAMPLE_RATE
from backend.models.schemas import LanguageInfo, VoiceInfo
from backend.services.audio_processor import resample_audio
from backend.services.voice_cloner import get_cloned_voice, list_cloned_voices

# Metadata for known Kokoro-v1.0 voices (only emitted if present in voices-v1.0.bin)
_KOKORO_META: dict[str, dict] = {
    "af_heart": {"name": "Heart (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Warm & Expressive", "kokoro_lang": "en-us", "chars": ["natural", "warm", "expressive"]},
    "af_bella": {"name": "Bella (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Clear & Friendly", "kokoro_lang": "en-us", "chars": ["clear", "friendly", "conversational"]},
    "af_nicole": {"name": "Nicole (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Soft & Intimate", "kokoro_lang": "en-us", "chars": ["soft", "calm", "narrator"]},
    "af_sarah": {"name": "Sarah (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Professional", "kokoro_lang": "en-us", "chars": ["professional", "articulate"]},
    "af_sky": {"name": "Sky (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Bright & Upbeat", "kokoro_lang": "en-us", "chars": ["bright", "energetic"]},
    "af_nova": {"name": "Nova (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Modern & Crisp", "kokoro_lang": "en-us", "chars": ["crisp", "modern"]},
    "af_river": {"name": "River (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "female", "style": "Calm Storyteller", "kokoro_lang": "en-us", "chars": ["calm", "storytelling"]},
    "am_adam": {"name": "Adam (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "male", "style": "Deep Narrator", "kokoro_lang": "en-us", "chars": ["deep", "narrator", "authoritative"]},
    "am_michael": {"name": "Michael (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "male", "style": "Balanced & Clear", "kokoro_lang": "en-us", "chars": ["balanced", "professional"]},
    "am_fenrir": {"name": "Fenrir (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "male", "style": "Rich & Dramatic", "kokoro_lang": "en-us", "chars": ["dramatic", "motivational"]},
    "am_echo": {"name": "Echo (US)", "lang": "en", "lang_name": "English", "accent": "American", "gender": "male", "style": "Smooth & Calm", "kokoro_lang": "en-us", "chars": ["smooth", "calm"]},
    "bf_emma": {"name": "Emma (UK)", "lang": "en", "lang_name": "English", "accent": "British", "gender": "female", "style": "Refined British", "kokoro_lang": "en-gb", "chars": ["refined", "articulate"]},
    "bf_isabella": {"name": "Isabella (UK)", "lang": "en", "lang_name": "English", "accent": "British", "gender": "female", "style": "Warm British", "kokoro_lang": "en-gb", "chars": ["warm", "storytelling"]},
    "bm_george": {"name": "George (UK)", "lang": "en", "lang_name": "English", "accent": "British", "gender": "male", "style": "Classic British", "kokoro_lang": "en-gb", "chars": ["classic", "narrator"]},
    "bm_lewis": {"name": "Lewis (UK)", "lang": "en", "lang_name": "English", "accent": "British", "gender": "male", "style": "Modern British", "kokoro_lang": "en-gb", "chars": ["modern", "friendly"]},
    "ff_siwis": {"name": "Siwis (FR)", "lang": "fr", "lang_name": "French", "accent": "Metropolitan", "gender": "female", "style": "Natural French", "kokoro_lang": "fr-fr", "chars": ["natural", "expressive", "clear"]},
    "ef_dora": {"name": "Dora (ES)", "lang": "es", "lang_name": "Spanish", "accent": "Castilian", "gender": "female", "style": "Warm Spanish", "kokoro_lang": "es", "chars": ["warm", "friendly"]},
    "em_alex": {"name": "Alex (ES)", "lang": "es", "lang_name": "Spanish", "accent": "Castilian", "gender": "male", "style": "Clear Spanish", "kokoro_lang": "es", "chars": ["clear", "professional"]},
    "em_santa": {"name": "Santa (ES)", "lang": "es", "lang_name": "Spanish", "accent": "Castilian", "gender": "male", "style": "Deep Storyteller", "kokoro_lang": "es", "chars": ["deep", "storytelling"]},
}

_PIPER_GENDER_HINTS = {
    "kareem": "male",
    "thorsten": "male",
    "kerstin": "female",
    "tom": "male",
    "siwis": "female",
    "davefx": "male",
    "lessac": "female",
    "ryan": "male",
}

_LANG_DISPLAY = {
    "en": ("English", "English"),
    "fr": ("French", "Français"),
    "es": ("Spanish", "Español"),
    "de": ("German", "Deutsch"),
    "ar": ("Arabic (MSA)", "العربية الفصحى"),
    "ary": ("Moroccan Darija", "الدارجة المغربية"),
}

ALL_EMOTIONS = [
    "neutral", "happy", "sad", "angry", "calm", "excited",
    "professional", "friendly", "narrator", "storytelling", "motivational", "whispering",
]


class ModelManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._kokoro: Optional[Kokoro] = None
        self._piper_voices: dict[str, PiperVoice] = {}
        self._mms_model = None
        self._mms_tokenizer = None
        self._favorites: set[str] = self._load_favorites()

    def _load_favorites(self) -> set[str]:
        if FAVORITES_FILE.exists():
            try:
                data = json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))
                return set(data) if isinstance(data, list) else set()
            except Exception:
                return set()
        return set()

    def toggle_favorite(self, voice_id: str) -> bool:
        with self._lock:
            if voice_id in self._favorites:
                self._favorites.remove(voice_id)
                is_fav = False
            else:
                self._favorites.add(voice_id)
                is_fav = True
            FAVORITES_FILE.write_text(json.dumps(sorted(self._favorites), indent=2), encoding="utf-8")
            return is_fav

    def _kokoro_paths(self) -> Optional[tuple[Path, Path]]:
        model_path = KOKORO_DIR / "kokoro-v1.0.int8.onnx"
        if not model_path.exists():
            model_path = KOKORO_DIR / "kokoro-v1.0.onnx"
        voices_path = KOKORO_DIR / "voices-v1.0.bin"
        if model_path.exists() and voices_path.exists():
            return model_path, voices_path
        return None

    def get_kokoro(self) -> Kokoro:
        with self._lock:
            if self._kokoro is None:
                paths = self._kokoro_paths()
                if not paths:
                    raise RuntimeError("Kokoro ONNX model files are not installed in models/kokoro/.")
                self._kokoro = Kokoro(str(paths[0]), str(paths[1]))
            return self._kokoro

    def get_piper(self, model_stem: str) -> PiperVoice:
        with self._lock:
            if model_stem not in self._piper_voices:
                onnx_path = PIPER_DIR / f"{model_stem}.onnx"
                if not onnx_path.exists():
                    raise RuntimeError(f"Piper model '{model_stem}' is not installed in models/piper/.")
                self._piper_voices[model_stem] = PiperVoice.load(str(onnx_path), use_cuda=False)
            return self._piper_voices[model_stem]

    def get_mms_ara(self):
        with self._lock:
            if self._mms_model is None:
                if not (MMS_ARA_DIR / "config.json").exists():
                    raise RuntimeError("MMS-TTS-ARA model is not installed in models/mms-tts-ara/.")
                from transformers import AutoTokenizer, VitsModel

                self._mms_tokenizer = AutoTokenizer.from_pretrained(str(MMS_ARA_DIR))
                self._mms_model = VitsModel.from_pretrained(str(MMS_ARA_DIR))
                self._mms_model.eval()
            return self._mms_model, self._mms_tokenizer

    def list_voices(self) -> list[VoiceInfo]:
        """Return ONLY voices genuinely backed by installed models (plus user-created cloned profiles)."""
        voices: list[VoiceInfo] = []

        # 1. Kokoro voices
        if self._kokoro_paths():
            try:
                kokoro = self.get_kokoro()
                available = set(kokoro.get_voices())
                for v_key, meta in _KOKORO_META.items():
                    if v_key not in available:
                        continue
                    vid = f"kokoro:{v_key}"
                    voices.append(
                        VoiceInfo(
                            id=vid,
                            name=meta["name"],
                            engine="kokoro",
                            language=meta["lang"],
                            language_name=meta["lang_name"],
                            accent=meta["accent"],
                            gender=meta["gender"],
                            style=meta["style"],
                            characteristics=meta["chars"],
                            supported_emotions=ALL_EMOTIONS,
                            is_cloned=False,
                            is_favorite=vid in self._favorites,
                            sample_rate=24000,
                            installed=True,
                        )
                    )
            except Exception:
                pass

        # 2. Piper voices on disk
        if PIPER_DIR.exists():
            for onnx_file in sorted(PIPER_DIR.glob("*.onnx")):
                stem = onnx_file.stem
                cfg_file = PIPER_DIR / f"{stem}.onnx.json"
                if not cfg_file.exists():
                    continue
                try:
                    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                except Exception:
                    continue
                lang_obj = cfg.get("language", {})
                lang_family = lang_obj.get("family", "en")
                region = lang_obj.get("region", "")
                lang_name = _LANG_DISPLAY.get(lang_family, (lang_obj.get("name_english", lang_family), ""))[0]
                dataset = cfg.get("dataset", stem.split("-")[1] if "-" in stem else stem)
                quality_tag = stem.split("-")[-1] if "-" in stem else "medium"
                sr = int(cfg.get("audio", {}).get("sample_rate", 22050))
                gender = _PIPER_GENDER_HINTS.get(dataset.lower(), "neutral")
                vid = f"piper:{stem}"
                voices.append(
                    VoiceInfo(
                        id=vid,
                        name=f"{dataset.capitalize()} ({region or lang_family.upper()})",
                        engine="piper",
                        language=lang_family,
                        language_name=lang_name,
                        accent=region or lang_family.upper(),
                        gender=gender,
                        style=f"Neural VITS ({quality_tag})",
                        characteristics=["fast", "offline", quality_tag],
                        supported_emotions=ALL_EMOTIONS,
                        is_cloned=False,
                        is_favorite=vid in self._favorites,
                        sample_rate=sr,
                        installed=True,
                    )
                )

        # 3. Meta MMS-TTS Arabic / Darija VITS (Male + Female + Deep + Soft across ary & ar)
        if (MMS_ARA_DIR / "config.json").exists():
            mms_profiles = [
                ("mms:mms-tts-ara", "Youssef — Darija (VITS)", "ary", "Moroccan Darija", "Maghreb", "male", "Direct Character VITS", ["darija-optimized", "natural-vowels", "offline"]),
                ("mms:mms-tts-ara-female", "Salma — Darija Female (VITS)", "ary", "Moroccan Darija", "Maghreb", "female", "Female-Adapted VITS", ["darija-optimized", "female-adapted", "offline"]),
                ("mms:mms-tts-ara-warm", "Karim — Darija Deep (VITS)", "ary", "Moroccan Darija", "Maghreb", "male", "Deep Narrator VITS", ["darija-optimized", "deep", "narrator"]),
                ("mms:mms-tts-ara-soft", "Nadia — Darija Soft (VITS)", "ary", "Moroccan Darija", "Maghreb", "female", "Soft & Calm VITS", ["darija-optimized", "soft", "calm"]),
                ("mms:ar-msa-male", "Omar — Arabic MSA (VITS)", "ar", "Arabic (MSA)", "MSA", "male", "Direct Character VITS", ["msa", "natural-vowels", "offline"]),
                ("mms:ar-msa-female", "Amina — Arabic Female (VITS)", "ar", "Arabic (MSA)", "MSA", "female", "Female-Adapted VITS", ["msa", "female-adapted", "offline"]),
            ]
            for vid, vname, vlang, vlname, vaccent, vgender, vstyle, vchars in mms_profiles:
                voices.append(
                    VoiceInfo(
                        id=vid,
                        name=vname,
                        engine="mms",
                        language=vlang,
                        language_name=vlname,
                        accent=vaccent,
                        gender=vgender,  # type: ignore[arg-type]
                        style=vstyle,
                        characteristics=vchars,
                        supported_emotions=ALL_EMOTIONS,
                        is_cloned=False,
                        is_favorite=vid in self._favorites,
                        sample_rate=16000,
                        installed=True,
                    )
                )

        # 3b. Additional Piper Arabic (ar_JO) Female & Deep Narrator voices when installed
        if (PIPER_DIR / "ar_JO-kareem-medium.onnx").exists():
            piper_ar_extras = [
                ("piper:ar_JO-kareem-female", "Layla (AR Female)", "female", "Female-Adapted VITS", ["clear", "female-adapted", "offline"]),
                ("piper:ar_JO-kareem-deep", "Tariq (AR Deep)", "male", "Deep Narrator VITS", ["deep", "narrator", "offline"]),
            ]
            for vid, vname, vgender, vstyle, vchars in piper_ar_extras:
                voices.append(
                    VoiceInfo(
                        id=vid,
                        name=vname,
                        engine="piper",
                        language="ar",
                        language_name="Arabic (MSA)",
                        accent="JO / MSA",
                        gender=vgender,  # type: ignore[arg-type]
                        style=vstyle,
                        characteristics=vchars,
                        supported_emotions=ALL_EMOTIONS,
                        is_cloned=False,
                        is_favorite=vid in self._favorites,
                        sample_rate=22050,
                        installed=True,
                    )
                )

        # 4. Cloned voice profiles (consent-verified)
        for prof in list_cloned_voices():
            lang_name = _LANG_DISPLAY.get(prof.language, (prof.language.upper(), ""))[0]
            voices.append(
                VoiceInfo(
                    id=prof.id,
                    name=f"{prof.name} (Cloned)",
                    engine="cloned",
                    language=prof.language,
                    language_name=lang_name,
                    accent=prof.accent,
                    gender=prof.gender,
                    style="Cloned Reference Profile",
                    characteristics=["cloned", "consent-verified", f"{prof.estimated_f0_hz}Hz"],
                    supported_emotions=ALL_EMOTIONS,
                    is_cloned=True,
                    is_favorite=prof.id in self._favorites,
                    consent_owner=prof.consent_owner,
                    sample_rate=TARGET_SAMPLE_RATE,
                    installed=True,
                )
            )

        return voices

    def list_languages(self) -> list[LanguageInfo]:
        voices = self.list_voices()
        out: list[LanguageInfo] = []
        for code, (name, native) in _LANG_DISPLAY.items():
            if code == "ary":
                # Darija uses Arabic neural voice + Arabizi/Moroccan normalizer
                matching = [v for v in voices if v.language in ("ary", "ar")]
                notes = "Uses Arabic neural model with Moroccan Darija Arabizi & expression preprocessing"
            else:
                matching = [v for v in voices if v.language == code]
                notes = ""
            if matching:
                engines = sorted({v.engine for v in matching})
                out.append(
                    LanguageInfo(
                        code=code,
                        name=name,
                        native_name=native,
                        voice_count=len(matching),
                        engines=engines,
                        notes=notes,
                    )
                )
        return out

    def resolve_voice_id(self, requested_voice_id: Optional[str], lang: str) -> str:
        """Pick requested voice if installed, otherwise select best installed voice for language."""
        voices = self.list_voices()
        if not voices:
            raise RuntimeError("No TTS models are currently installed.")
        if requested_voice_id:
            for v in voices:
                if v.id == requested_voice_id:
                    return v.id

        # Preferred defaults per language
        preferred = {
            "en": "kokoro:af_heart",
            "fr": "kokoro:ff_siwis",
            "es": "kokoro:ef_dora",
            "de": "piper:de_DE-thorsten-high",
            "ar": "piper:ar_JO-kareem-medium",
            "ary": "mms:mms-tts-ara",
        }
        pref = preferred.get(lang)
        if pref and any(v.id == pref for v in voices):
            return pref

        target_lang = "ar" if lang == "ary" else lang
        for v in voices:
            if v.language == target_lang:
                return v.id
        return voices[0].id

    def synthesize_chunk(
        self,
        voice_id: str,
        text: str,
        lang: str,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int, float, float]:
        """Synthesize a single text chunk. Returns (audio_float32, sample_rate, extra_pitch_st, extra_warmth_db)."""
        extra_pitch = 0.0
        extra_warmth = 0.0
        effective_voice_id = voice_id

        if voice_id.startswith("cloned_"):
            prof = get_cloned_voice(voice_id)
            if not prof:
                raise RuntimeError(f"Cloned voice profile '{voice_id}' not found.")
            effective_voice_id = prof.base_voice_id
            extra_pitch = prof.pitch_shift_semitones
            extra_warmth = prof.timbre_brightness
            speed = speed * prof.speaking_rate_factor

        if effective_voice_id.startswith("kokoro:"):
            v_key = effective_voice_id.split(":", 1)[1]
            meta = _KOKORO_META.get(v_key, {})
            kokoro_lang = meta.get("kokoro_lang", "en-us")
            kokoro = self.get_kokoro()
            samples, sr = kokoro.create(text, voice=v_key, speed=float(np.clip(speed, 0.5, 2.0)), lang=kokoro_lang)
            audio = resample_audio(np.asarray(samples, dtype=np.float32), int(sr), TARGET_SAMPLE_RATE)
            return audio, TARGET_SAMPLE_RATE, extra_pitch, extra_warmth

        if effective_voice_id.startswith("piper:"):
            stem = effective_voice_id.split(":", 1)[1]
            if stem == "ar_JO-kareem-female":
                stem = "ar_JO-kareem-medium"
                extra_pitch += 4.3
                extra_warmth -= 1.2
            elif stem == "ar_JO-kareem-deep":
                stem = "ar_JO-kareem-medium"
                extra_pitch -= 2.2
                extra_warmth += 1.6
            piper_voice = self.get_piper(stem)
            length_scale = 1.0 / float(np.clip(speed, 0.5, 2.0))
            syn_cfg = SynthesisConfig(
                length_scale=length_scale,
                noise_scale=0.52,
                noise_w_scale=0.62,
            )
            chunks_audio: list[np.ndarray] = []
            sr = TARGET_SAMPLE_RATE
            for ac in piper_voice.synthesize(text, syn_config=syn_cfg):
                sr = ac.sample_rate
                chunks_audio.append(ac.audio_float_array)
            if not chunks_audio:
                return np.zeros(int(TARGET_SAMPLE_RATE * 0.1), dtype=np.float32), TARGET_SAMPLE_RATE, extra_pitch, extra_warmth
            raw = np.concatenate(chunks_audio).astype(np.float32)
            audio = resample_audio(raw, sr, TARGET_SAMPLE_RATE)
            return audio, TARGET_SAMPLE_RATE, extra_pitch, extra_warmth

        if effective_voice_id in (
            "mms:mms-tts-ara",
            "mms:mms-tts-ara-female",
            "mms:mms-tts-ara-warm",
            "mms:mms-tts-ara-soft",
            "mms:ar-msa-male",
            "mms:ar-msa-female",
        ):
            import torch

            mms_model, mms_tok = self.get_mms_ara()
            mms_model.speaking_rate = float(np.clip(speed, 0.5, 2.0))
            inputs = mms_tok(text, return_tensors="pt")
            with torch.no_grad():
                waveform = mms_model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
            sr = int(getattr(mms_model.config, "sampling_rate", 16000))
            audio = resample_audio(waveform, sr, TARGET_SAMPLE_RATE)
            if effective_voice_id in ("mms:mms-tts-ara-female", "mms:ar-msa-female"):
                extra_pitch += 4.2
                extra_warmth -= 1.2
            elif effective_voice_id == "mms:mms-tts-ara-soft":
                extra_pitch += 3.2
                extra_warmth += 0.5
            elif effective_voice_id == "mms:mms-tts-ara-warm":
                extra_pitch -= 2.0
                extra_warmth += 1.5
            return audio, TARGET_SAMPLE_RATE, extra_pitch, extra_warmth

        raise RuntimeError(f"Unsupported voice ID '{effective_voice_id}'.")


model_manager = ModelManager()
