"""Intelligent multilingual text preprocessing, language detection, and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List
from langdetect import detect, DetectorFactory
from num2words import num2words

from backend.config import MAX_CHUNK_CHARS

DetectorFactory.seed = 42

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
ARABIZI_DIGITS_RE = re.compile(r"\b[a-zA-Z]*[235789][a-zA-Z]+[235789a-zA-Z]*\b|\b[a-zA-Z]+[235789][a-zA-Z]*\b")

DARIJA_ARABIC_MARKERS = {
    "واخا", "بزاف", "مزيان", "كيفاش", "لاباس", "شنو", "علاش", "ديال",
    "غادي", "فاش", "دابا", "صافي", "خويا", "ختي", "هانية", "شوية",
    "بغيت", "ماشي", "فين", "كاين", "والو", "زوين", "حيت", "باش", "عافاك",
    "تبارك", "سمحلي", "مرحبا", "بالسلامة", "انشاء", "شحال",
}

DARIJA_LATIN_MARKERS = {
    "labas", "kifach", "wakha", "bzzaf", "bzaf", "mzyan", "mezyan", "choukran",
    "shukran", "safi", "daba", "hanya", "khoya", "khti", "chno", "ashno",
    "3lach", "3afak", "3lik", "9ahwa", "7amdullah", "hamdullah", "bghit",
    "machi", "fin", "kayn", "walou", "walo", "zwin", "zwina", "bach",
    "ghadi", "dyal", "dial", "salam", "marhba", "bslama", "bezzaf",
    "chwiya", "shwiya", "inchaallah", "inchallah", "allah", "sma7li",
}

# Curated Moroccan Darija Arabizi -> vocalized Arabic lexicon for natural pronunciation
DARIJA_LEXICON: dict[str, str] = {
    "salam": "سَلام",
    "slm": "سَلام",
    "alikom": "عَلَيكُم",
    "3likom": "عَلَيكُم",
    "3likoum": "عَلَيكُم",
    "labas": "لاباس",
    "3lik": "عْليك",
    "3la": "عْلى",
    "kifach": "كيفاش",
    "kifash": "كيفاش",
    "kidayr": "كِدايْر",
    "kidayra": "كِدايْرا",
    "wakha": "واخّا",
    "waxa": "واخّا",
    "bzzaf": "بْزّاف",
    "bzaf": "بْزّاف",
    "bezzaf": "بْزّاف",
    "mzyan": "مَزيان",
    "mezyan": "مَزيان",
    "mzyana": "مَزيانة",
    "choukran": "شُكْراً",
    "shoukran": "شُكْراً",
    "shukran": "شُكْراً",
    "chokran": "شُكْراً",
    "safi": "صافي",
    "daba": "دابا",
    "hanya": "هانية",
    "khoya": "خويا",
    "khouya": "خويا",
    "khti": "خْتي",
    "okhti": "أُخْتي",
    "chno": "شْنو",
    "shno": "شْنو",
    "ashno": "أَشْنو",
    "3lach": "عْلاش",
    "3lash": "عْلاش",
    "3afak": "عافاك",
    "afak": "عافاك",
    "bghit": "بْغيت",
    "bghiti": "بْغيتي",
    "machi": "ماشي",
    "mashi": "ماشي",
    "fin": "فين",
    "kayn": "كاين",
    "kayna": "كاينة",
    "walou": "والو",
    "walo": "والو",
    "zwin": "زْوين",
    "zwina": "زْوينة",
    "bach": "باش",
    "bash": "باش",
    "ghadi": "غادي",
    "dyal": "ديال",
    "dial": "ديال",
    "marhba": "مَرْحَبا",
    "merhba": "مَرْحَبا",
    "bslama": "بْالسّلامة",
    "bislama": "بْالسّلامة",
    "chwiya": "شْوِيّة",
    "shwiya": "شْوِيّة",
    "inchaallah": "إن شاء الله",
    "inchallah": "إن شاء الله",
    "hamdullah": "الحَمدُ لله",
    "7amdullah": "الحَمدُ لله",
    "lhamdoulillah": "الحَمدُ لله",
    "9ahwa": "قَهْوة",
    "qahwa": "قَهْوة",
    "atay": "أَتاي",
    "dar": "دار",
    "khdam": "خْدَم",
    "khedma": "خَدْمة",
    "flous": "فْلوس",
    "flouss": "فْلوس",
    "smahli": "سْمَح لي",
    "sma7li": "سْمَح لي",
    "ana": "أَنا",
    "2ana": "أَنا",
    "nta": "نْتا",
    "nti": "نْتي",
    "howa": "هُوَ",
    "hiya": "هِيَ",
    "hna": "حْنا",
    "7na": "حْنا",
    "ntoma": "نْتوما",
    "homa": "هُما",
    "lyoum": "ليوم",
    "ghda": "غْدّا",
    "lbareh": "البارَح",
    "chhal": "شْحال",
    "shhal": "شْحال",
    "mrhba": "مَرْحَبا",
    "bik": "بيك",
    "bikom": "بيكُم",
    "f": "ف",
    "mn": "مْن",
    "men": "مْن",
    "m3a": "مْعَ",
    "ila": "إلى",
    "w": "و",
    "ou": "و",
    "had": "هاد",
    "hada": "هادا",
    "hadi": "هادي",
    "hadou": "هادو",
    "maghrib": "المَغْرِب",
    "lmaghrib": "المَغْرِب",
    "casablanca": "الدار البَيْضاء",
    "rabat": "الرّباط",
    "marrakech": "مُرّاكُش",
    "tanger": "طَنْجة",
    "fes": "فاس",
    "kayban": "كَايْبان",
    "kiban": "كِيْبان",
    "wach": "واش",
    "wash": "واش",
    "yak": "ياك",
    "haka": "هاكّا",
    "hakak": "هاكّاك",
    "m3ak": "مْعاك",
    "m3akom": "مْعاكُم",
    "3andi": "عَنْدي",
    "3andek": "عَنْدَك",
    "3ando": "عَنْدو",
    "ma3ndich": "ماعَنْديش",
    "dyali": "دْيالي",
    "diali": "دْيالي",
    "dyalk": "دْيالَك",
    "kulchi": "كُلْشي",
    "kolchi": "كُلْشي",
    "koulchi": "كُلْشي",
    "lkhedma": "لْخَدْمة",
    "khedma": "خَدْمة",
    "dirham": "دِرْهَم",
    "drhem": "دِرْهَم",
    "sa7bi": "صاحْبي",
    "sahbi": "صاحْبي",
    "sba7": "صْباح",
    "sbah": "صْباح",
    "lkhir": "لْخير",
    "khir": "خير",
    "msa": "مْسا",
    "nhark": "نْهارَك",
    "mabrouk": "مَبْروك",
    "mbrouk": "مَبْروك",
    "tbarkallah": "تْبارَك الله",
    "lah": "الله",
    "iyeh": "إيه",
    "wah": "واه",
    "la": "لا",
    "bla": "بْلا",
    "fhamt": "فْهَمْت",
    "fhamti": "فْهَمْتي",
    "mafhmtch": "مافْهَمْتش",
    "chof": "شوف",
    "chouf": "شوف",
    "sma3": "سْمَع",
    "goul": "كول",
    "gol": "كول",
    "aji": "أَجي",
    "sir": "سير",
    "yallah": "يَلّاه",
    "yalah": "يَلّاه",
}

# Phonetic vocalization for Arabic-script Moroccan Darija
DARIJA_ARABIC_VOCALIZATION: dict[str, str] = {
    "سلام": "سَلام",
    "السلام": "السَّلام",
    "عليكم": "عَلَيكُم",
    "لاباس": "لاباس",
    "عليك": "عْلِيك",
    "كيفاش": "كِيفاش",
    "داير": "دايْر",
    "دايرة": "دايْرة",
    "واخا": "واخّا",
    "بزاف": "بْزّاف",
    "مزيان": "مَزْيان",
    "مزيانة": "مَزْيانة",
    "شنو": "شْنو",
    "اشنو": "أَشْنو",
    "علاش": "عْلاش",
    "ديال": "دْيال",
    "ديالي": "دْيالي",
    "غادي": "غادي",
    "غادية": "غادْية",
    "فاش": "فاش",
    "دابا": "دابَا",
    "صافي": "صافي",
    "خويا": "خويا",
    "ختي": "خْتي",
    "هانية": "هانْية",
    "شوية": "شْوِيّة",
    "بغيت": "بْغِيت",
    "بغيتي": "بْغِيتي",
    "ماشي": "ماشي",
    "فين": "فِين",
    "كاين": "كايْن",
    "كاينة": "كايْنة",
    "والو": "والو",
    "زوين": "زْوِين",
    "زوينة": "زْوِينة",
    "حيت": "حِيت",
    "باش": "باش",
    "عافاك": "عافاك",
    "شكراً": "شُكْراً",
    "شكرا": "شُكْراً",
    "سمح": "سْمَح",
    "مرحبا": "مَرْحَبا",
    "بالسلامة": "بْالسَّلامة",
    "تبارك": "تْبارَك",
    "كلشي": "كُلْشي",
    "اليوم": "لْيُوم",
    "غدا": "غَدّا",
    "البارح": "لْبارَح",
    "شحال": "شْحال",
    "واش": "واش",
    "ياك": "ياك",
    "هاكا": "هاكّا",
    "معاك": "مْعاك",
    "عندي": "عَنْدي",
    "عندك": "عَنْدَك",
    "الخدمة": "لْخَدْمة",
    "الفلوس": "لْفْلوس",
    "قهوة": "قَهْوة",
    "أتاي": "أَتاي",
    "مبروك": "مَبْروك",
    "صباح": "صْباح",
    "الخير": "لْخِير",
    "يلاه": "يَلّاه",
    "أجي": "أَجي",
    "سير": "سِير",
    "شوف": "شُوف",
}


@dataclass
class TextChunk:
    text: str
    paragraph_end: bool = False
    language: str = "en"


def detect_language(text: str, requested: str = "auto") -> str:
    """Detect language among en, fr, es, de, ar, ary (Moroccan Darija)."""
    if requested and requested != "auto":
        return requested

    stripped = text.strip()
    if not stripped:
        return "en"

    arabic_chars = len(ARABIC_RE.findall(stripped))
    total_alpha = sum(1 for c in stripped if c.isalpha())

    if arabic_chars > 0 and arabic_chars >= max(3, total_alpha * 0.25):
        tokens = set(re.findall(r"[\u0600-\u06FF]+", stripped))
        if tokens & DARIJA_ARABIC_MARKERS:
            return "ary"
        return "ar"

    lower_tokens = set(re.findall(r"[a-zA-Z0-9]+", stripped.lower()))
    darija_hits = len(lower_tokens & DARIJA_LATIN_MARKERS)
    if darija_hits >= 2 or (darija_hits >= 1 and ARABIZI_DIGITS_RE.search(stripped)):
        return "ary"

    try:
        lang = detect(stripped)
        if lang in ("en", "fr", "es", "de", "ar"):
            return lang
        if lang.startswith("pt") or lang.startswith("ca"):
            return "es"
        if lang.startswith("nl"):
            return "de"
    except Exception:
        pass
    return "en"


def _arabizi_word_to_arabic(word: str) -> str:
    lower = word.lower()
    if lower in DARIJA_LEXICON:
        return DARIJA_LEXICON[lower]

    # Digraphs & Arabizi digit rules
    s = lower
    replacements = [
        ("tch", "تش"),
        ("kh", "خ"),
        ("gh", "غ"),
        ("ch", "ش"),
        ("sh", "ش"),
        ("th", "ث"),
        ("dh", "ذ"),
        ("ou", "و"),
        ("oo", "و"),
        ("ee", "ي"),
        ("ai", "اي"),
        ("ay", "اي"),
        ("ei", "ي"),
        ("3", "ع"),
        ("7", "ح"),
        ("9", "ق"),
        ("2", "أ"),
        ("5", "خ"),
        ("8", "غ"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)

    char_map = {
        "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "َ", "f": "ف",
        "g": "ك", "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل",
        "m": "م", "n": "ن", "o": "و", "p": "ب", "q": "ق", "r": "ر",
        "s": "س", "t": "ت", "u": "و", "v": "ف", "w": "و", "x": "كس",
        "y": "ي", "z": "ز",
    }
    out = []
    for i, ch in enumerate(s):
        if "\u0600" <= ch <= "\u06FF":
            out.append(ch)
        elif ch in char_map:
            if ch == "e" and i == 0:
                out.append("إ")
            else:
                out.append(char_map[ch])
        else:
            out.append(ch)
    res = "".join(out)
    return res if res else word


def transliterate_darija_latin(text: str) -> str:
    """Convert Latin-script Darija (Arabizi) tokens into Arabic script for natural TTS."""
    def _replace_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        # Keep pure numbers as numbers so num2words handles them
        if tok.isdigit():
            return tok
        return _arabizi_word_to_arabic(tok)

    return re.sub(r"[A-Za-z0-9]+", _replace_token, text)


def _safe_num2words(num_str: str, lang: str) -> str:
    n2w_lang = {
        "en": "en",
        "fr": "fr",
        "es": "es",
        "de": "de",
        "ar": "ar",
        "ary": "ar",
    }.get(lang, "en")
    try:
        if "." in num_str:
            val = float(num_str)
            return num2words(val, lang=n2w_lang)
        val = int(num_str)
        return num2words(val, lang=n2w_lang)
    except Exception:
        return num_str


def normalize_text(text: str, lang: str) -> str:
    """Clean, expand abbreviations/numbers/dates, and normalize text for TTS."""
    t = text.strip()
    if not t:
        return ""

    # Remove unsupported control characters and emojis/ornaments while keeping punctuation & Arabic diacritics
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", t)
    t = t.replace("\u200b", "").replace("\ufeff", "")
    # Remove Arabic tatweel/kashida
    t = t.replace("\u0640", "")

    # Normalize whitespace and quotes
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    t = re.sub(r"[ \t]+", " ", t)

    # For Darija: handle Moroccan letters, Arabizi transliteration, and Arabic vocalization
    if lang == "ary":
        t = t.replace("گ", "ق").replace("ڨ", "ق").replace("ڤ", "ف").replace("پ", "ب").replace("چ", "تش")
        arabic_count = len(ARABIC_RE.findall(t))
        latin_count = len(re.findall(r"[A-Za-z]", t))
        if latin_count > arabic_count:
            t = transliterate_darija_latin(t)
        else:
            # Vocalize known Arabic-script Darija words for accurate Moroccan vowelization
            t = re.sub(
                r"[\u0600-\u06FF]+",
                lambda m: DARIJA_ARABIC_VOCALIZATION.get(m.group(0), m.group(0)),
                t,
            )

    # Language-specific abbreviations & symbols
    if lang == "fr":
        abbrevs = [
            (r"\bM\.\s*", "Monsieur "),
            (r"\bMme\.?\s*", "Madame "),
            (r"\bMlle\.?\s*", "Mademoiselle "),
            (r"\bDr\.?\s*", "Docteur "),
            (r"\bProf\.?\s*", "Professeur "),
            (r"\betc\.", "et cetera"),
            (r"\bkm/h\b", "kilomètres par heure"),
            (r"\bkm\b", "kilomètres"),
            (r"%", " pour cent"),
            (r"€", " euros"),
            (r"\$", " dollars"),
        ]
    elif lang == "en":
        abbrevs = [
            (r"\bMr\.?\s*", "Mister "),
            (r"\bMrs\.?\s*", "Missus "),
            (r"\bMs\.?\s*", "Miss "),
            (r"\bDr\.?\s*", "Doctor "),
            (r"\bProf\.?\s*", "Professor "),
            (r"\be\.g\.", "for example"),
            (r"\bi\.e\.", "that is"),
            (r"\betc\.", "et cetera"),
            (r"\bkm/h\b", "kilometers per hour"),
            (r"\bkm\b", "kilometers"),
            (r"%", " percent"),
            (r"€", " euros"),
            (r"\$", " dollars"),
        ]
    elif lang == "es":
        abbrevs = [
            (r"\bSr\.?\s*", "Señor "),
            (r"\bSra\.?\s*", "Señora "),
            (r"\bDr\.?\s*", "Doctor "),
            (r"\betc\.", "etcétera"),
            (r"%", " por ciento"),
            (r"€", " euros"),
            (r"\$", " dólares"),
        ]
    elif lang == "de":
        abbrevs = [
            (r"\bHr\.?\s*", "Herr "),
            (r"\bFr\.?\s*", "Frau "),
            (r"\bDr\.?\s*", "Doktor "),
            (r"\bz\.B\.", "zum Beispiel"),
            (r"\busw\.", "und so weiter"),
            (r"%", " Prozent"),
            (r"€", " Euro"),
            (r"\$", " Dollar"),
        ]
    else:  # ar / ary
        abbrevs = [
            (r"%", " في المئة"),
            (r"€", " يورو"),
            (r"\$", " دولار"),
        ]

    for pattern, repl in abbrevs:
        t = re.sub(pattern, repl, t, flags=re.IGNORECASE)

    # Time normalization e.g. 14:30 -> 14 30
    def _time_repl(m: re.Match[str]) -> str:
        hh, mm = m.group(1), m.group(2)
        h_w = _safe_num2words(hh, lang)
        m_w = _safe_num2words(mm, lang)
        if lang == "fr":
            return f"{h_w} heures {m_w}" if int(mm) > 0 else f"{h_w} heures"
        if lang == "en":
            return f"{h_w} {m_w}" if int(mm) > 0 else f"{h_w} o'clock"
        if lang in ("ar", "ary"):
            return f"الساعة {h_w} و {m_w} دقيقة" if int(mm) > 0 else f"الساعة {h_w}"
        return f"{h_w} {m_w}"

    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", _time_repl, t)

    # Date normalization DD/MM/YYYY or DD-MM-YYYY
    def _date_repl(m: re.Match[str]) -> str:
        d, mo, y = m.group(1), m.group(2), m.group(3)
        return f"{_safe_num2words(d, lang)} {_safe_num2words(mo, lang)} {_safe_num2words(y, lang)}"

    t = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _date_repl, t)

    # Standalone numbers (up to 9 digits)
    t = re.sub(r"\b\d{1,9}(?:\.\d{1,3})?\b", lambda m: _safe_num2words(m.group(0), lang), t)

    # Ensure terminal punctuation for natural intonation
    if t and t[-1] not in ".!?؟۔…":
        t += "."

    return re.sub(r"[ \t]+", " ", t).strip()


def segment_text(text: str, lang: str, max_chars: int = MAX_CHUNK_CHARS) -> List[TextChunk]:
    """Split text into paragraphs and natural sentence chunks for seamless synthesis."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+|\r\n\r\n+", text.strip()) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    chunks: List[TextChunk] = []
    sent_splitter = re.compile(r"(?<=[.!?؟۔…])\s+")

    for p_idx, para in enumerate(paragraphs):
        sentences = [s.strip() for s in sent_splitter.split(para) if s.strip()]
        buffer = ""
        for s_idx, sent in enumerate(sentences):
            is_last_sent_in_para = s_idx == len(sentences) - 1
            if len(sent) > max_chars:
                if buffer:
                    chunks.append(TextChunk(text=buffer, paragraph_end=False, language=lang))
                    buffer = ""
                # Split long sentence by comma / semicolon / words
                sub_parts = re.split(r"(?<=[,;،؛:])\s+", sent)
                sub_buf = ""
                for sp_idx, sp in enumerate(sub_parts):
                    if len(sub_buf) + len(sp) + 1 <= max_chars:
                        sub_buf = f"{sub_buf} {sp}".strip()
                    else:
                        if sub_buf:
                            chunks.append(TextChunk(text=sub_buf, paragraph_end=False, language=lang))
                        if len(sp) <= max_chars:
                            sub_buf = sp
                        else:
                            words = sp.split()
                            w_buf = ""
                            for w in words:
                                if len(w_buf) + len(w) + 1 <= max_chars:
                                    w_buf = f"{w_buf} {w}".strip()
                                else:
                                    if w_buf:
                                        chunks.append(TextChunk(text=w_buf, paragraph_end=False, language=lang))
                                    w_buf = w
                            sub_buf = w_buf
                if sub_buf:
                    chunks.append(TextChunk(text=sub_buf, paragraph_end=is_last_sent_in_para, language=lang))
            else:
                if len(buffer) + len(sent) + 1 <= max_chars:
                    buffer = f"{buffer} {sent}".strip()
                else:
                    if buffer:
                        chunks.append(TextChunk(text=buffer, paragraph_end=False, language=lang))
                    buffer = sent
                if is_last_sent_in_para and buffer:
                    chunks.append(TextChunk(text=buffer, paragraph_end=True, language=lang))
                    buffer = ""
        if buffer:
            chunks.append(TextChunk(text=buffer, paragraph_end=True, language=lang))

    return chunks
