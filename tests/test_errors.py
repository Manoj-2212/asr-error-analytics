import pytest

from asr_analytics.errors import CATEGORIES, TAXONOMY, classify, is_runaway, loop_positions, proper_noun_tokens
from asr_analytics.metrics import evaluate_pair


def labels(ref, hyp, lang="en"):
    return [(r.kind, r.category) for r in classify(evaluate_pair(ref, hyp, lang), ref, lang)]


@pytest.mark.parametrize("ref, hyp, lang, expected", [
    ("he has 15 dogs", "he has 50 dogs", "en", ("sub", "Number")),
    ("tiene quince perros", "tiene cinco perros", "es", ("sub", "Number")),
    ("we met Khandelwal there", "we met kandil there", "en", ("sub", "Name or proper noun")),
    ("the waters rose", "the water rose", "en", ("sub", "Word ending")),
    ("use the brake now", "use the break now", "en", ("sub", "Similar sound or form")),
    ("the chakras open", "the shockwaves open", "en", ("sub", "Different word")),
    ("he lives in town", "he lives and town", "en", ("sub", "Function word swap")),
    ("go to the park", "go to park", "en", ("del", "Missing function word")),
    ("a somewhat odd day", "a odd day", "en", ("del", "Missing content word")),
    ("a good day", "a very good happy day", "en", ("ins", "Extra content word")),
    ("a good day", "a good the day", "en", ("ins", "Extra function word")),
    ("he left early", "he left left early", "en", ("ins", "Repeated word")),
    ("él esta aquí", "él está aquí", "es", ("sub", "Spelling variant")),
    ("जहाज़ आया", "जहाज आया", "hi", ("sub", "Spelling variant")),
    ("यह घर है", "yah घर है", "hi", ("sub", "Wrong script")),
])
def test_each_rule(ref, hyp, lang, expected):
    assert expected in labels(ref, hyp, lang)


def test_word_boundary_needs_identical_letters():
    assert {c for _, c in labels("he saw every one there", "he saw everyone there")} == {"Word boundary"}
    assert "Word boundary" not in {c for _, c in labels("he saw every one there", "he saw evening there")}


def test_truncated_ending():
    result = labels("the quick brown fox jumps over", "the quick brown")
    assert result == [("del", "Truncated ending")] * 3
    assert "Truncated ending" not in {c for _, c in labels("big old brown fox ran", "big old brown")}


def test_repetition_loop_and_runaway():
    ref, hyp = "he went home", "he went home home home home home home"
    assert "Repetition loop" in {c for _, c in labels(ref, hyp)}
    assert is_runaway("go home " * 5, 4)
    assert is_runaway("one two three four five six seven eight nine ten eleven twelve", 4)
    assert not is_runaway("a normal sentence with no loop", 6)


def test_loops_in_the_reference_are_not_errors():
    ref = "no no no no he said"
    assert "Repetition loop" not in {c for _, c in labels(ref, "no no no no he sad")}


def test_loop_positions():
    assert loop_positions("a b c a b c a b c".split()) == set(range(9))
    assert loop_positions("a b a b a b".split()) == set()             # three repeats of a pair can be speech
    assert loop_positions("x a a a a y".split()) == {1, 2, 3, 4}


def test_proper_nouns_skip_sentence_start_and_caseless_scripts():
    names = proper_noun_tokens("The city of Goma was hit. People in Kigali left, I think.", "en")
    assert names == {"goma", "kigali"}
    assert proper_noun_tokens("गोमा शहर", "hi") == set()


def test_one_record_per_error_with_known_labels():
    ref = "In 2002 Goma was destroyed by lava from the Nyiragongo volcano"
    ev = evaluate_pair(ref, "in 2012 goma was the story by lover from near gongo volcano and")
    records = classify(ev, ref, "en")
    assert len(records) == ev.errors
    assert all(r.category in CATEGORIES and r.severity == TAXONOMY[r.category][1] and 0 <= r.ref_position <= 1 for r in records)
