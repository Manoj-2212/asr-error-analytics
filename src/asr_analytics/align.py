"""Word alignment by minimum edit distance.

Several alignments usually share the same minimum number of edits. WER is identical for all of
them, but the *pairing* matters for error analysis, so ties are broken by total character
dissimilarity of the substituted pairs: hearing "form" for "a farm" pairs form with farm and
counts "a" as deleted, not the reverse. Remaining ties resolve in a fixed order, so results are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from rapidfuzz.distance import Levenshtein


@dataclass(frozen=True)
class Op:
    kind: str              # "equal" | "sub" | "del" | "ins"
    ref: str | None
    hyp: str | None
    ref_idx: int | None
    hyp_idx: int | None


@lru_cache(maxsize=200_000)
def char_similarity(a: str, b: str) -> float:
    return Levenshtein.normalized_similarity(a, b)


def align_words(ref: list[str], hyp: list[str]) -> list[Op]:
    n, m = len(ref), len(hyp)
    # Costs are (edits, dissimilarity) packed in one float; dissimilarity sums stay far below 1.
    scale = 1.0 / (2.0 * (n + m + 1))
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    gap = 1.0 + 0.5 * scale        # keeps "insert + delete" from beating a poor substitution
    for i in range(1, n + 1):
        cost[i][0] = i * gap
    for j in range(1, m + 1):
        cost[0][j] = j * gap
    back = [["" for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        row, prev, r = cost[i], cost[i - 1], ref[i - 1]
        for j in range(1, m + 1):
            h = hyp[j - 1]
            if r == h:
                best, move = prev[j - 1], "equal"
            else:
                best, move = prev[j - 1] + 1.0 + scale * (1.0 - char_similarity(r, h)), "sub"
            if prev[j] + gap < best - 1e-12:
                best, move = prev[j] + gap, "del"
            if row[j - 1] + gap < best - 1e-12:
                best, move = row[j - 1] + gap, "ins"
            row[j], back[i][j] = best, move
    ops, i, j = [], n, m
    while i or j:
        move = "ins" if i == 0 else "del" if j == 0 else back[i][j]
        if move in ("equal", "sub"):
            i, j = i - 1, j - 1
            ops.append(Op(move, ref[i], hyp[j], i, j))
        elif move == "del":
            i -= 1
            ops.append(Op("del", ref[i], None, i, None))
        else:
            j -= 1
            ops.append(Op("ins", None, hyp[j], None, j))
    return ops[::-1]
