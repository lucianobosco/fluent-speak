"""Word error rate (WER): how far a transcription drifts from what was really said.

WER = (substitutions + insertions + deletions) / reference words

Text is normalized before comparing, because nobody cares that the model writes
"¿qué?" where the reference says "que": casing, accents and punctuation are not
transcription errors for our purposes.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Punctuation and symbols that do not count as an error
_PUNTUACION = re.compile(r"[^\w\s]", re.UNICODE)
_ESPACIOS = re.compile(r"\s+")


def normalize(text: str, *, strip_accents: bool = True) -> str:
    """Make the text comparable: lowercase, no punctuation, no extra whitespace.

    Args:
        text: The text to normalize.
        strip_accents: Drop accents. Whisper sometimes accents words differently
            and that should not count as a transcription error.
    """
    text = text.lower().strip()
    if strip_accents:
        text = "".join(
            c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
        )
    text = _PUNTUACION.sub(" ", text)
    return _ESPACIOS.sub(" ", text).strip()


@dataclass(frozen=True)
class WerResult:
    """The breakdown of the error, not just the final number."""

    wer: float
    substitutions: int
    insertions: int
    deletions: int
    reference_words: int

    @property
    def hits(self) -> int:
        return self.reference_words - self.substitutions - self.deletions

    @property
    def percent(self) -> float:
        return self.wer * 100


def word_error_rate(reference: str, hypothesis: str, *, strip_accents: bool = True) -> WerResult:
    """Compare two texts and return the breakdown of the error.

    With an empty reference: 0 if the hypothesis is empty too, 1 if it made
    something up.
    """
    ref = normalize(reference, strip_accents=strip_accents).split()
    hyp = normalize(hypothesis, strip_accents=strip_accents).split()

    if not ref:
        return WerResult(0.0 if not hyp else 1.0, 0, len(hyp), 0, 0)

    # Word-level Levenshtein, keeping only two rows: the full matrix is not
    # needed and would waste memory on long sentences.
    previous = list(range(len(hyp) + 1))
    # each entry is (substitutions, insertions, deletions)
    ops_previous = [(0, i, 0) for i in range(len(hyp) + 1)]

    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        ops_current = [(0, 0, i)]
        for j, hyp_word in enumerate(hyp, start=1):
            if ref_word == hyp_word:
                cost, ops = previous[j - 1], ops_previous[j - 1]
            else:
                candidates = (
                    (previous[j - 1] + 1, _plus(ops_previous[j - 1], subs=1)),  # substitute
                    (current[j - 1] + 1, _plus(ops_current[j - 1], ins=1)),  # insert
                    (previous[j] + 1, _plus(ops_previous[j], dels=1)),  # delete
                )
                cost, ops = min(candidates, key=lambda c: c[0])
            current.append(cost)
            ops_current.append(ops)
        previous, ops_previous = current, ops_current

    subs, ins, dels = ops_previous[-1]
    return WerResult((subs + ins + dels) / len(ref), subs, ins, dels, len(ref))


def _plus(
    ops: tuple[int, int, int], *, subs: int = 0, ins: int = 0, dels: int = 0
) -> tuple[int, int, int]:
    return (ops[0] + subs, ops[1] + ins, ops[2] + dels)
