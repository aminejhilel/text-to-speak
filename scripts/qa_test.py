"""Comprehensive end-to-end QA test suite for VoxNeural AI TTS Engine."""

from __future__ import annotations

import io
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.main import app


def main() -> None:
    client = TestClient(app)

    print("1. Testing /api/health ...")
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    health = r.json()
    print("   Health:", health)
    assert health["voices_installed"] >= 10

    print("2. Testing /api/tts/voices and /api/tts/languages ...")
    voices = client.get("/api/tts/voices").json()
    langs = client.get("/api/tts/languages").json()
    print(f"   Voices: {len(voices)}, Languages: {[l['code'] for l in langs]}")
    assert {l["code"] for l in langs} >= {"en", "fr", "es", "de", "ar", "ary"}

    created_ids: list[str] = []

    test_cases = [
        ("English + Numbers/Dates", "en", "kokoro:af_heart", "happy", "wav", "Hello Dr. Smith! Today is 19/12/2026 at 14:30, and 100% of our 42 tests are running!"),
        ("French + Abbreviations", "fr", "kokoro:ff_siwis", "friendly", "mp3", "Bonjour M. Dupont ! Il est 09:15 et la vitesse est de 120 km/h à 95% de réussite."),
        ("Spanish", "es", "kokoro:ef_dora", "calm", "ogg", "¡Hola! Hoy es un gran día para probar la síntesis de voz neuronal en español."),
        ("German", "de", "piper:de_DE-thorsten-high", "professional", "flac", "Guten Tag! Dr. Weber erklärt z.B. 25 Prozent Wachstum im Jahr 2026."),
        ("Arabic MSA + Diacritics", "ar", "piper:ar_JO-kareem-medium", "narrator", "wav", "مَرْحَباً بِكُمْ! هذا نِظامُ تَحْويلِ النَّصِّ إلى كَلامٍ بِجَوْدَةٍ عالِيَةٍ."),
        ("Moroccan Darija (Arabizi)", "ary", "mms:mms-tts-ara", "friendly", "wav", "Salam labas 3lik khoya! Kifach dayr lyoum? Wakha bzzaf, kulchi mzyan w hanya, choukran!"),
        ("Moroccan Darija Female (Arabic script)", "ary", "mms:mms-tts-ara-female", "happy", "wav", "سلام لاباس عليك؟ كيفاش داير اليوم؟ كلشي مزيان وبزاف د الخير، شكراً!"),
        ("Whispering Emotion + Special Chars", "en", "kokoro:af_nicole", "whispering", "wav", "Shh... listen closely ★ ~ @ # — this is a quiet secret."),
    ]

    print("3. Testing multilingual synthesis & all 4 audio formats ...")
    for label, lang, vid, emo, fmt, txt in test_cases:
        t0 = time.perf_counter()
        resp = client.post(
            "/api/tts/generate",
            json={
                "text": txt,
                "language": lang,
                "voice_id": vid,
                "emotion": emo,
                "format": fmt,
                "quality": "high",
            },
        )
        assert resp.status_code == 200, f"{label} failed: {resp.text}"
        data = resp.json()
        assert data["mode"] == "sync", data
        item = data["item"]
        created_ids.append(item["id"])
        dt = time.perf_counter() - t0
        audio_resp = client.get(item["audio_url"])
        assert audio_resp.status_code == 200 and len(audio_resp.content) > 1000
        print(
            f"   [OK] {label}: lang={item['detected_language']}, emo={item['detected_emotion']}, "
            f"dur={item['duration_seconds']}s, size={item['file_size_bytes']}B, fmt={item['format']}, wall={dt:.2f}s"
        )

    print("4. Testing long multi-paragraph async job & progress tracking ...")
    long_text = (
        "Paragraph one introduces our local neural speech architecture. It handles multiple sentences smoothly.\n\n"
        "Paragraph two demonstrates long-form narration with natural breathing pauses between paragraphs. "
        "Even with several hundred characters, the voice identity remains completely consistent.\n\n"
        "Paragraph three concludes the test with numbers like 2026 and abbreviations such as Dr. Lee."
    )
    resp = client.post(
        "/api/tts/generate",
        json={"text": long_text, "language": "auto", "emotion": "auto", "format": "wav", "background": True},
    )
    assert resp.status_code == 200, resp.text
    job = resp.json()["job"]
    job_id = job["job_id"]
    for _ in range(240):
        st = client.get(f"/api/tts/jobs/{job_id}").json()
        if st["status"] == "completed":
            created_ids.append(st["result"]["id"])
            print(f"   [OK] Async job completed: chunks={st['result']['chunks_count']}, dur={st['result']['duration_seconds']}s")
            break
        assert st["status"] != "failed", st
        time.sleep(0.25)
    else:
        raise AssertionError("Async job timed out")

    print("5. Testing voice preview endpoint ...")
    prev = client.post("/api/tts/preview", json={"voice_id": "kokoro:am_adam", "language": "en"})
    assert prev.status_code == 200 and len(prev.content) > 1000
    print(f"   [OK] Preview WAV size={len(prev.content)}B")

    print("6. Testing consent-gated Voice Cloning ...")
    # Verify rejection without consent
    bad_clone = client.post(
        "/api/tts/clone",
        data={"name": "Unauth", "language": "en", "base_voice_id": "kokoro:af_heart", "consent_confirmed": "false", "consent_owner": "Speaker"},
        files={"file": ("ref.wav", prev.content, "audio/wav")},
    )
    assert bad_clone.status_code == 403, f"Expected 403 without consent, got {bad_clone.status_code}"

    good_clone = client.post(
        "/api/tts/clone",
        data={"name": "QA Authorized Voice", "language": "en", "base_voice_id": "kokoro:am_adam", "consent_confirmed": "true", "consent_owner": "QA Tester"},
        files={"file": ("ref.wav", prev.content, "audio/wav")},
    )
    assert good_clone.status_code == 200, good_clone.text
    prof = good_clone.json()
    print(f"   [OK] Cloned profile created: {prof['id']}, F0={prof['estimated_f0_hz']}Hz, shift={prof['pitch_shift_semitones']}st")

    # Synthesize with cloned voice
    cloned_gen = client.post(
        "/api/tts/generate",
        json={"text": "Testing synthesized speech using my authorized cloned voice profile.", "voice_id": prof["id"], "format": "wav"},
    )
    assert cloned_gen.status_code == 200, cloned_gen.text
    c_item = cloned_gen.json()["item"]
    assert c_item["is_cloned"] is True
    created_ids.append(c_item["id"])
    print(f"   [OK] Cloned synthesis succeeded: dur={c_item['duration_seconds']}s, is_cloned={c_item['is_cloned']}")

    # Clean up test cloned profile & test history items
    del_clone = client.delete(f"/api/tts/clone/{prof['id']}")
    assert del_clone.status_code == 200
    for cid in created_ids:
        client.delete(f"/api/tts/history/{cid}")

    print("\nALL QA TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
