"""Per-language facts used by normalization and error classification."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    script: str
    has_case: bool = True            # capital letters can reveal proper nouns
    function_words: frozenset = field(default_factory=frozenset)
    number_words: frozenset = field(default_factory=frozenset)


def _w(text: str) -> frozenset:
    return frozenset(unicodedata.normalize("NFKC", text).split())


LANGUAGES = {
    "en": Language("en", "English", "LATIN", True,
        _w("a an the of to in on at by for from with and or but if as is are was were be been being am it its "
           "he she they we you i his her their our your my me him them us this that these those there not no "
           "do does did has have had will would can could should may might must so than then which who what "
           "when where how also into about over up out"),
        _w("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
           "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred "
           "thousand million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth")),
    "es": Language("es", "Spanish", "LATIN", True,
        _w("el la los las un una unos unas de del a al en y e o u que se su sus lo le les con por para como es "
           "son fue era ser está están han ha no más pero si sí este esta estos estas ese esa eso esto muy ya "
           "también sin sobre entre cuando donde hay"),
        _w("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis "
           "diecisiete dieciocho diecinueve veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa "
           "cien ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos "
           "novecientos mil millón millones primer primera primero segundo segunda tercer tercera")),
    "hi": Language("hi", "Hindi", "DEVANAGARI", False,
        _w("का के की को से में पर ने और या है हैं था थे थी हो होता होती होते कि यह ये वह वे इस उस इन उन जो तो ही भी "
           "नहीं एक कर करने किया गया गई गए जा जाता जाती रहा रहे रही लिए साथ तक अपने अपनी अपना कुछ सकते सकता सकती"),
        _w("शून्य एक दो तीन चार पांच पाँच छह छः सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
           "बीस तीस चालीस पचास साठ सत्तर अस्सी नब्बे सौ हजार हज़ार लाख करोड़ पहला पहली पहले दूसरा दूसरी दूसरे तीसरा")),
    # Uploads only: evaluated with language-neutral rules (no word lists).
    "fr": Language("fr", "French", "LATIN"),
    "de": Language("de", "German", "LATIN", False),   # all nouns are capitalised, so case is no evidence
    "it": Language("it", "Italian", "LATIN"),
    "pt": Language("pt", "Portuguese", "LATIN"),
    "ta": Language("ta", "Tamil", "TAMIL", False),
    "te": Language("te", "Telugu", "TELUGU", False),
    "bn": Language("bn", "Bengali", "BENGALI", False),
    "mr": Language("mr", "Marathi", "DEVANAGARI", False),
}


def get_language(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        raise ValueError(f"Unsupported language code '{code}'. Supported: {', '.join(LANGUAGES)}") from None


def language_name(code: str) -> str:
    return LANGUAGES[code].name if code in LANGUAGES else code


def word_script(word: str) -> str | None:
    """Dominant Unicode script of a word's letters, or None when it has no letters."""
    counts: dict[str, int] = {}
    for ch in word:
        if ch.isalpha():
            script = unicodedata.name(ch, "UNKNOWN").split()[0]
            counts[script] = counts.get(script, 0) + 1
    return max(counts, key=counts.get) if counts else None
