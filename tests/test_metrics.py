"""WER and CER against hand calculation, an exhaustive search and the jiwer library."""
import itertools
import random
from functools import lru_cache

import jiwer
import pytest

from asr_analytics.align import align_words
from asr_analytics.metrics import corpus_rate, evaluate_pair


def test_hand_calculated_example():
    ev = evaluate_pair("the cat sat on the mat", "the cat sit on mat now")
    assert (ev.hits, ev.subs, ev.dels, ev.ins, ev.ref_words) == (4, 1, 1, 1, 6)
    assert ev.wer == pytest.approx(3 / 6)


def test_perfect_empty_and_above_one():
    assert evaluate_pair("hello there", "Hello, there!").wer == 0
    empty = evaluate_pair("hello there", "")
    assert (empty.dels, empty.wer, empty.cer) == (2, 1.0, 1.0)
    assert evaluate_pair("yes", "well yes indeed sir").wer == 3.0


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError, match="undefined"):
        evaluate_pair("...", "something")


def test_cer_counts_characters():
    ev = evaluate_pair("abcd", "abxd")
    assert (ev.char_edits, ev.ref_chars, ev.cer) == (1, 4, 0.25)


def test_corpus_rate_pools_counts():
    assert corpus_rate([1, 0], [2, 98]) == pytest.approx(0.01)      # not the mean of 50% and 0%


def _brute(ref, hyp):
    @lru_cache(None)
    def d(i, j):
        if i == 0 or j == 0:
            return i + j
        return min(d(i - 1, j - 1) + (ref[i - 1] != hyp[j - 1]), d(i - 1, j) + 1, d(i, j - 1) + 1)
    return d(len(ref), len(hyp))


def test_minimum_edits_on_every_small_pair():
    words = ("a", "b", "ab")
    seqs = [s for n in range(4) for s in itertools.product(words, repeat=n)]
    for ref, hyp in itertools.product(seqs, seqs):
        assert sum(o.kind != "equal" for o in align_words(list(ref), list(hyp))) == _brute(ref, hyp)


def test_matches_jiwer_on_random_text():
    rng, vocab = random.Random(3), "the a cat cats sat mat on in and dog ran fast".split()
    for _ in range(400):
        ref = " ".join(rng.choices(vocab, k=rng.randint(1, 25)))
        hyp = " ".join(rng.choices(vocab, k=rng.randint(0, 30)))
        ev = evaluate_pair(ref, hyp, "en", "raw")
        assert ev.wer == pytest.approx(jiwer.wer(ref, hyp))
        assert ev.cer == pytest.approx(jiwer.cer(ref, hyp))


def test_alignment_rebuilds_both_texts_and_counts_balance():
    rng = random.Random(5)
    for _ in range(200):
        ref, hyp = rng.choices("abcdef", k=rng.randint(0, 12)), rng.choices("abcdef", k=rng.randint(0, 12))
        ops = align_words(ref, hyp)
        assert [o.ref for o in ops if o.ref] == ref and [o.hyp for o in ops if o.hyp] == hyp
        assert [o.ref_idx for o in ops if o.ref_idx is not None] == list(range(len(ref)))


def test_ties_pair_similar_words():
    ops = align_words("a farm is".split(), "form is".split())
    assert [(o.kind, o.ref, o.hyp) for o in ops[:2]] == [("del", "a", None), ("sub", "farm", "form")]


def test_long_runaway_output_stays_minimal():
    ref, hyp = "one two three four".split(), ["one"] + ["two"] * 400
    assert sum(o.kind != "equal" for o in align_words(ref, hyp)) == 399
