"""Text normalization: decides which differences count as recognition errors.

Three profiles are available so their effect can be measured instead of hidden:

raw       whitespace only: case and punctuation count as errors
basic     lower case, punctuation and symbols removed
standard  basic, plus spelled-out numbers -> digits, UK -> US spelling and contraction
          and unit expansion for English; local digits -> 0-9 for every language

Two deliberate differences from OpenAI's reference normalizer:
* combining marks are kept. OpenAI's basic normalizer replaces them with spaces, which cuts
  Hindi words apart at each vowel sign and changes the word count that WER divides by.
* text in parentheses is kept, because FLEURS speakers read it aloud.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .languages import get_language

PROFILES = ("standard", "basic", "raw")

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_CONTRACTIONS = [(re.compile(p), r) for p, r in [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"),
    (r"\blet's\b", "let us"), (r"n't\b", " not"), (r"'re\b", " are"), (r"'ll\b", " will"),
    (r"'ve\b", " have"), (r"'m\b", " am"),
    # "'s" is expanded after pronouns only; elsewhere it is nearly always a possessive.
    (r"\b(it|he|she|that|there|what|who|where|here|how)'s\b", r"\1 is"),
    (r"\b((?:[a-z]\.){2,})", lambda m: m.group(1).replace(".", "") + " "),        # u.s. -> us, p.m. -> pm
    (r"(?<![a-z])km\s*/\s*h\b|(?<![a-z])kmh\b|(?<![a-z])kph\b", " kilometers per hour"), (r"(?<![a-z])mph\b", " miles per hour"),
    (r"(?<![a-z])km\b", " kilometers"), (r"(?<![a-z])kg\b", " kilograms"), (r"(?<![a-z])cm\b", " centimeters"), (r"(?<![a-z])mm\b", " millimeters"),
    (r"(?<=\d)(\s*)ft\b", " feet"), (r"(?<=\d)(\s*)mi\b", " miles"),
    (r"\bmr\b\.?", "mister"), (r"\bmrs\b\.?", "missus"), (r"\bdr\b\.?", "doctor"),
]]
_MULTIPLIERS = {"hundred", "thousand", "million", "billion", "trillion"}
_NUMBER_BREAK = re.compile(r"(?<=\d)\.?\s+(?=[$¢€£]?\d|(?:" + "|".join(sorted(get_language("en").number_words - _MULTIPLIERS)) + r")\b)")


@lru_cache(maxsize=1)
def _english_tools():
    from .vendor.whisper_normalizers.english import EnglishNumberNormalizer, EnglishSpellingNormalizer
    return EnglishNumberNormalizer(), EnglishSpellingNormalizer()


def _strip_symbols(text: str, keep: str = "") -> str:
    out = []
    for ch in text:
        if ch in keep:
            out.append(ch)
        elif unicodedata.category(ch)[0] in "SP":
            out.append(" ")
        elif unicodedata.category(ch) == "Cf":   # zero-width joiners carry no sound
            continue
        else:
            out.append(ch)
    return "".join(out)


def _ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() and unicodedata.digit(c, None) is not None
                   else c for c in text)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _english(text: str) -> str:
    numbers, spelling = _english_tools()
    for pattern, replacement in _CONTRACTIONS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    text = re.sub(r"(\d):(\d\d)\b", r"\1.\2", text)          # 6:30 and 6.30 are the same spoken time
    text = re.sub(r"\.([^0-9]|$)", r" \1", text)
    text = text.replace("'", "")
    text = _strip_symbols(text, keep=".%$¢€£")
    # The number normalizer glues neighbouring digit groups together ("in 1976, 30%" -> "197630%"),
    # so it only ever sees one of them at a time. "20 million" must stay together.
    parts = _NUMBER_BREAK.split(_collapse(text))
    text = spelling(" ".join(numbers(p) for p in parts))
    text = re.sub(r"[.$¢€£]([^0-9])", r" \1", text)
    text = re.sub(r"([^0-9])%", r"\1 ", text)
    return re.sub(r"[.$¢€£]$", "", text)


@lru_cache(maxsize=50_000)
def normalize(text: str, language: str = "en", profile: str = "standard") -> str:
    """Return the text as the scorer sees it: words separated by single spaces."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown normalization profile '{profile}'. Choose from {PROFILES}")
    get_language(language)  # validates the code
    text = unicodedata.normalize("NFKC", str(text or "")).translate(_APOSTROPHES)
    if profile == "raw":
        return _collapse(text)
    text = re.sub(r"\[(\w)\]", r"\1", text)                  # editorial "[w]hile"
    text = text.lower()
    if profile == "basic":
        return _collapse(_strip_symbols(text.replace("'", "")))
    text = _ascii_digits(text)
    if language == "en":
        return _collapse(_english(text))
    text = re.sub(r"(\d)[.,](\d{3})\b", r"\1\2", text)     # thousands separators
    return _collapse(_strip_symbols(text.replace("'", "" if language not in ("fr", "it") else " ")))
