"""Rule-based error taxonomy.

Each edit operation gets exactly one category: the first matching rule, in the order listed in
TAXONOMY. The rule name is stored with it. Categories describe *what the text shows*; they are
automatic labels, not verified causes. Independent flags (proper noun, number, short word,
function word) are stored next to the category, because one error can be several of these.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache

import jellyfish

from .align import Op, char_similarity
from .languages import get_language, word_script
from .metrics import Evaluation
from .normalize import normalize

# category: (applies to, severity, rule shown to the user)
TAXONOMY: dict[str, tuple[str, str, str]] = {
    "Repetition loop": ("ins, sub", "critical", "The word lies in a stretch where the output repeats itself: 1-2 words at least 4 times in a row, or a phrase of 3-60 words at least 3 times."),
    "Wrong script": ("sub, ins", "critical", "The output word is written in a different alphabet than the language uses (Latin letters in Hindi, for example)."),
    "Word boundary": ("sub, del, ins", "minor", "Neighbouring errors contain the same letters once spaces are removed ('every one' / 'everyone')."),
    "Truncated ending": ("del", "critical", "The word is one of 3 or more consecutive deletions that reach the end of the reference."),
    "Number": ("sub, del, ins", "critical", "Either word contains a digit or is in the language's list of number words."),
    "Spelling variant": ("sub", "minor", "The words are identical after accents, nukta and nasal marks are removed."),
    "Name or proper noun": ("sub, del", "major", "The reference word is capitalised in the middle of a sentence. Only for languages where capitals mark names."),
    "Function word swap": ("sub", "minor", "Both words are in the language's list of articles, prepositions and similar words ('in' / 'and')."),
    "Word ending": ("sub", "minor", "The words share their first 3+ letters, covering at least 60% of the longer word, and differ only after that."),
    "Similar sound or form": ("sub", "major", "English: same Metaphone code. All languages: at least 60% character similarity."),
    "Different word": ("sub", "major", "A substitution that none of the rules above explains."),
    "Repeated word": ("del, ins", "minor", "The missing or extra word equals the word right next to it."),
    "Missing function word": ("del", "minor", "A deleted word from the language's list of articles, prepositions and similar words."),
    "Missing content word": ("del", "major", "Any other deleted word."),
    "Extra function word": ("ins", "minor", "An inserted word from the function-word list."),
    "Extra content word": ("ins", "major", "Any other inserted word."),
}
CATEGORIES = list(TAXONOMY)
SEVERITIES = ["critical", "major", "minor"]
SHORT_WORD_MAX = 3


@dataclass
class ErrorRecord:
    op_index: int
    kind: str
    ref_word: str | None
    hyp_word: str | None
    ref_position: float            # 0 = start of the reference, 1 = end
    category: str
    severity: str
    rule: str
    is_proper_noun: int
    is_number: int
    is_short: int
    is_function_word: int
    similarity: float | None

    def as_row(self) -> dict:
        return asdict(self)


def proper_noun_tokens(reference: str, language: str) -> set[str]:
    """Normalized forms of words capitalised mid-sentence. Sentence-initial words are skipped:
    their capital letter says nothing."""
    if not get_language(language).has_case:
        return set()
    found: set[str] = set()
    for sentence in re.split(r"(?<=[.!?:])\s+", unicodedata.normalize("NFKC", reference)):
        for word in sentence.split()[1:]:
            bare = word.strip("\"'“”‘’«»()[]¿¡,.;:!?-–—")
            if bare[:1].isupper() and bare not in ("I",) and not bare.startswith(("I'", "I’")):
                found.update(t for t in normalize(bare, language).split() if len(t) > 1 and not t[0].isdigit())
    return found


@lru_cache(maxsize=50_000)
def is_number(word: str | None, language: str) -> bool:
    return bool(word) and (any(c.isdigit() for c in word) or word in get_language(language).number_words)


@lru_cache(maxsize=50_000)
def _strip_marks(word: str) -> str:
    # Accents (Latin), nukta and nasal signs (Indic). Vowel signs stay: they change the word.
    decomposed = unicodedata.normalize("NFD", word)
    if word_script(word) == "LATIN":
        return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    drop = ("NUKTA", "CANDRABINDU", "ANUSVARA")
    return "".join(c for c in decomposed if not unicodedata.name(c, "").endswith(drop))


def _word_ending(a: str, b: str) -> bool:
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return shared >= 3 and shared >= 0.6 * max(len(a), len(b))


def _sounds_alike(a: str, b: str, language: str) -> bool:
    if language == "en" and a.isascii() and b.isascii() and a.isalpha() and b.isalpha():
        code = jellyfish.metaphone(a)
        if code and code == jellyfish.metaphone(b):
            return True
    return char_similarity(a, b) >= 0.6


def loop_positions(words: list[str], max_period: int = 60) -> set[int]:
    """Indexes of words inside a phrase repeated in a row: 4+ times for 1-2 words, 3+ times for longer phrases."""
    hits: set[int] = set()
    for period in range(1, min(max_period, len(words) // 3) + 1):
        min_repeats = 4 if period <= 2 else 3
        i = 0
        while i + period < len(words):
            j = i
            while j + period < len(words) and words[j] == words[j + period]:
                j += 1
            length = j - i + period
            if length >= min_repeats * period:
                hits.update(range(i, i + length))
                i += length
            else:
                i = max(j, i + 1)
    # One very long "word" made of a repeated unit, common when no spaces are produced.
    hits.update(i for i, w in enumerate(words) if len(w) > 24 and re.search(r"(.{1,6}?)\1{5,}", w))
    return hits


def is_runaway(hyp_norm: str, ref_words: int) -> bool:
    """Decoder failure: a repetition loop, or output at least 3 times longer than the reference."""
    words = hyp_norm.split()
    return bool(loop_positions(words)) or len(words) >= max(12, 3 * ref_words)


def _boundary_ops(ops: list[Op]) -> set[int]:
    """Operations inside a run of errors whose reference and output letters are identical without spaces."""
    hits: set[int] = set()
    start = 0
    while start < len(ops):
        if ops[start].kind == "equal":
            start += 1
            continue
        end = start
        while end < len(ops) and ops[end].kind != "equal":
            end += 1
        for i in range(start, end):
            for j in range(i + 2, min(end, i + 5) + 1):
                ref = "".join(o.ref or "" for o in ops[i:j])
                hyp = "".join(o.hyp or "" for o in ops[i:j])
                if ref and ref == hyp:
                    hits.update(range(i, j))
        start = end
    return hits


def classify(evaluation: Evaluation, reference: str, language: str) -> list[ErrorRecord]:
    """Label every non-matching operation of one evaluated recording."""
    lang, ops = get_language(language), evaluation.ops
    names = proper_noun_tokens(reference, language)
    hyp_words, ref_words = evaluation.hyp_norm.split(), evaluation.ref_norm.split()
    loops = loop_positions(hyp_words) - loop_positions(ref_words)
    boundary = _boundary_ops(ops)
    tail = len(ops)
    while tail and ops[tail - 1].kind == "del":
        tail -= 1
    truncated = set(range(tail, len(ops))) if len(ops) - tail >= 3 else set()

    records, ref_seen = [], 0
    for k, op in enumerate(ops):
        position = ref_seen / max(1, len(ref_words) - 1)
        if op.ref is not None:
            ref_seen += 1
        if op.kind == "equal":
            continue
        word = op.ref if op.ref is not None else op.hyp
        name = op.ref in names if op.ref is not None else False
        number = is_number(op.ref, language) or is_number(op.hyp, language)
        function = word in lang.function_words
        script = word_script(op.hyp) if op.hyp else None

        if op.hyp_idx is not None and op.hyp_idx in loops:
            category = "Repetition loop"
        elif script and script != lang.script and not (op.ref and word_script(op.ref) == script):
            category = "Wrong script"
        elif k in boundary:
            category = "Word boundary"
        elif k in truncated:
            category = "Truncated ending"
        elif number:
            category = "Number"
        elif op.kind == "sub":
            if _strip_marks(op.ref) == _strip_marks(op.hyp):
                category = "Spelling variant"
            elif name:
                category = "Name or proper noun"
            elif op.ref in lang.function_words and op.hyp in lang.function_words:
                category = "Function word swap"
            elif _word_ending(op.ref, op.hyp):
                category = "Word ending"
            elif _sounds_alike(op.ref, op.hyp, language):
                category = "Similar sound or form"
            else:
                category = "Different word"
        else:
            words, idx = (ref_words, op.ref_idx) if op.kind == "del" else (hyp_words, op.hyp_idx)
            neighbours = words[max(0, idx - 1):idx] + words[idx + 1:idx + 2]
            if word in neighbours:
                category = "Repeated word"
            elif op.kind == "del":
                category = ("Name or proper noun" if name else
                            "Missing function word" if function else "Missing content word")
            else:
                category = "Extra function word" if function else "Extra content word"
        records.append(ErrorRecord(
            k, op.kind, op.ref, op.hyp, min(1.0, position), category, TAXONOMY[category][1], TAXONOMY[category][2],
            int(name), int(number), int(len(word) <= SHORT_WORD_MAX), int(function),
            char_similarity(op.ref, op.hyp) if op.kind == "sub" else None))
    return records
