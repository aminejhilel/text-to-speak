"""Emotion detection and acoustic expressiveness profile engine."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class EmotionProfile:
    name: str
    speed_factor: float
    pitch_semitones: float
    energy_gain: float
    pause_factor: float
    whisper_amount: float = 0.0
    warmth_db: float = 0.0


EMOTION_PROFILES: dict[str, EmotionProfile] = {
    "neutral": EmotionProfile("neutral", 1.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    "happy": EmotionProfile("happy", 1.04, 0.0, 1.06, 0.90, 0.0, 0.8),
    "sad": EmotionProfile("sad", 0.90, 0.0, 0.90, 1.30, 0.0, -0.8),
    "angry": EmotionProfile("angry", 1.08, 0.0, 1.14, 0.82, 0.0, 1.2),
    "calm": EmotionProfile("calm", 0.93, 0.0, 0.94, 1.22, 0.0, 0.6),
    "excited": EmotionProfile("excited", 1.09, 0.0, 1.10, 0.84, 0.0, 1.0),
    "professional": EmotionProfile("professional", 0.98, 0.0, 1.02, 1.05, 0.0, 0.5),
    "friendly": EmotionProfile("friendly", 1.01, 0.0, 1.03, 0.96, 0.0, 0.6),
    "narrator": EmotionProfile("narrator", 0.95, 0.0, 1.02, 1.18, 0.0, 1.0),
    "storytelling": EmotionProfile("storytelling", 0.96, 0.0, 1.02, 1.20, 0.0, 0.8),
    "motivational": EmotionProfile("motivational", 1.04, 0.0, 1.10, 0.95, 0.0, 1.2),
    "whispering": EmotionProfile("whispering", 0.92, 0.0, 0.82, 1.18, 0.55, -1.5),
}

_LEXICONS: dict[str, set[str]] = {
    "happy": {
        "happy", "joy", "wonderful", "great", "amazing", "awesome", "love", "fantastic",
        "heureux", "super", "génial", "merveilleux", "joie", "feliz", "genial",
        "glücklich", "wunderbar", "سعيد", "فرح", "رائع", "ممتاز", "زوين", "مزيان", "فرحان",
    },
    "sad": {
        "sad", "sorry", "unfortunately", "tragic", "cry", "tears", "lonely", "miss",
        "triste", "désolé", "malheureusement", "pleurer", "tristeza", "traurig", "leider",
        "حزين", "أسف", "مؤسف", "بكاء", "وحيد",
    },
    "angry": {
        "angry", "furious", "hate", "unacceptable", "terrible", "stop", "ridiculous",
        "colère", "furieux", "inacceptable", "horrible", "enojado", "wütend",
        "غاضب", "مستحيل", "سيء", "كفى",
    },
    "excited": {
        "wow", "incredible", "unbelievable", "breakthrough", "congratulations", "hurry",
        "incroyable", "félicitations", "fantastique", "increíble", "unglaublich",
        "مذهل", "مبروك", "تهانينا", "بزاف",
    },
    "calm": {
        "breathe", "relax", "peace", "quiet", "gentle", "meditation", "serene",
        "calme", "paix", "doucement", "respirer", "tranquilo", "ruhig",
        "هدوء", "سلام", "استرخاء", "سكينة", "هانية",
    },
    "motivational": {
        "believe", "achieve", "success", "never give up", "power", "dream", "courage",
        "réussir", "courage", "croire", "succès", "éxito", "erfolg",
        "نجاح", "أمل", "قوة", "ثقة", "تحدي",
    },
    "storytelling": {
        "once upon", "long ago", "chapter", "story", "legend", "kingdom", "suddenly",
        "il était une fois", "histoire", "légende", "había una vez", "es war einmal",
        "كان يا ما كان", "قصة", "حكاية",
    },
}


def detect_emotion(text: str, requested: str = "auto") -> EmotionProfile:
    """Resolve explicit emotion preset or detect context-aware emotion from text."""
    if requested and requested != "auto" and requested in EMOTION_PROFILES:
        return EMOTION_PROFILES[requested]

    lower = text.lower()
    tokens = set(re.findall(r"[\w\u0600-\u06FF]+", lower))

    scores: dict[str, int] = {k: 0 for k in _LEXICONS}
    for emo, words in _LEXICONS.items():
        for w in words:
            if " " in w:
                if w in lower:
                    scores[emo] += 2
            elif w in tokens:
                scores[emo] += 2

    exclamations = text.count("!")
    questions = text.count("?") + text.count("؟")
    ellipses = text.count("...") + text.count("…")

    if exclamations >= 2:
        scores["excited"] += 2
        scores["happy"] += 1
    if ellipses >= 1:
        scores["storytelling"] += 1
        scores["calm"] += 1

    best_emo = max(scores, key=lambda k: scores[k])
    if scores[best_emo] >= 2:
        return EMOTION_PROFILES[best_emo]

    if len(text) > 350:
        return EMOTION_PROFILES["narrator"]
    if questions >= 1 and exclamations == 0:
        return EMOTION_PROFILES["friendly"]
    return EMOTION_PROFILES["neutral"]
