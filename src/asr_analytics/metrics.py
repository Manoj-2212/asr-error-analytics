"""WER and CER.

WER = (S + D + I) / N, with N the number of reference words. It can exceed 1 because
insertions are unbounded. Corpus WER pools the counts, so long recordings weigh more;
mean utterance WER averages the per-recording rates. Both are reported, never mixed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import Levenshtein

from .align import Op, align_words
from .normalize import normalize


@dataclass
class Evaluation:
    ref_norm: str
    hyp_norm: str
    ops: list[Op]
    hits: int
    subs: int
    dels: int
    ins: int
    ref_words: int
    char_edits: int
    ref_chars: int

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins

    @property
    def wer(self) -> float:
        return self.errors / self.ref_words

    @property
    def cer(self) -> float:
        return self.char_edits / self.ref_chars


def evaluate_pair(reference: str, hypothesis: str, language: str = "en", profile: str = "standard") -> Evaluation:
    """Normalize, align and score one recording. A reference without words cannot be scored."""
    ref, hyp = normalize(reference, language, profile), normalize(hypothesis, language, profile)
    if not ref:
        raise ValueError("The reference transcript is empty after normalization, so WER is undefined.")
    ops = align_words(ref.split(), hyp.split())
    count = {k: sum(o.kind == k for o in ops) for k in ("equal", "sub", "del", "ins")}
    return Evaluation(ref, hyp, ops, count["equal"], count["sub"], count["del"], count["ins"],
                      len(ref.split()), Levenshtein.distance(ref, hyp), len(ref))


def corpus_rate(errors, totals) -> float:
    """Pooled error rate: sum of errors over sum of reference units."""
    total = float(np.sum(totals))
    return float(np.sum(errors)) / total if total else float("nan")
