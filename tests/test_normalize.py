import pytest

from asr_analytics.normalize import normalize


@pytest.mark.parametrize("a, b", [
    ("One-hundred percent.", "100%"), ("twentieth century", "20th century"), ("the colours", "The Colors!"),
    ("It's late", "it is late"), ("they can't", "they cannot"), ("1,234 people", "1234 people"), ("Dr. Smith", "Doctor Smith"),
    ("the U.S. army", "the US army"), ("at 5 p.m. today", "at 5 pm today"), ("30 km/h", "30 kilometers per hour"), ("70km/h", "70 kilometers per hour"), ("[w]hile", "while"), ("6 ft tall", "six feet tall"),
])
def test_english_equivalents(a, b):
    assert normalize(a) == normalize(b)


def test_neighbouring_numbers_stay_separate():
    assert normalize("In 1976, 30% of them") == "in 1976 30% of them"
    assert normalize("In 1976, thirty percent") == "in 1976 30%"
    assert normalize("20 million people") == "20000000 people"
    assert normalize("at 6:30") == normalize("at 6.30")
    assert normalize("nineteen seventy six") == "1976"


def test_possessive_is_not_expanded_to_is():
    assert normalize("the territory's past") == "the territorys past"


def test_text_in_parentheses_is_kept():
    assert normalize("hiking (long walks) is fun") == "hiking long walks is fun"


def test_hindi_vowel_signs_survive_and_word_count_is_right():
    text = "स्कीइंग मार्ग को एक हाईकिंग (लंबी पैदल यात्रा) मार्ग जैसा ही सोचें।"
    out = normalize(text, "hi")
    assert len(out.split()) == 12
    assert "मार्ग" in out.split() and "।" not in out


def test_reference_basic_normalizer_would_split_hindi_words():
    """Documents why OpenAI's basic normalizer is not used for Hindi."""
    from asr_analytics.vendor.whisper_normalizers.basic import BasicTextNormalizer
    assert len(BasicTextNormalizer()("मार्ग").split()) > 1


def test_devanagari_digits_become_ascii():
    assert normalize("५० लोग", "hi") == "50 लोग"


def test_spanish_accents_and_marks():
    assert normalize("¿Cuántos años? 1.234", "es") == "cuántos años 1234"


def test_profiles_and_errors():
    assert normalize("Hello,  World", "en", "raw") == "Hello, World"
    assert normalize("Two colours", "en", "basic") == "two colours"
    assert normalize(None) == ""
    with pytest.raises(ValueError, match="profile"):
        normalize("x", "en", "strict")
    with pytest.raises(ValueError, match="Unsupported language"):
        normalize("x", "xx")


@pytest.mark.parametrize("lang", ["en", "es", "hi"])
def test_idempotent(lang):
    text = {"en": "He paid $5 at 10:30, didn't he?", "es": "Pagó 5 € a las 10:30.", "hi": "उसने 5 रुपये दिए।"}[lang]
    once = normalize(text, lang)
    assert normalize(once, lang) == once
