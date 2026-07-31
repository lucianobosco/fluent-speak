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
    hip = normalize(hypothesis, strip_accents=strip_accents).split()

    if not ref:
        return WerResult(0.0 if not hip else 1.0, 0, len(hip), 0, 0)

    # Word-level Levenshtein, keeping only two rows: the full matrix is not
    # needed and would waste memory on long sentences.
    anterior = list(range(len(hip) + 1))
    ops_ant = [(0, i, 0) for i in range(len(hip) + 1)]  # (sust, ins, borr)

    for i, palabra_ref in enumerate(ref, start=1):
        current = [i]
        ops_act = [(0, 0, i)]
        for j, palabra_hip in enumerate(hip, start=1):
            if palabra_ref == palabra_hip:
                coste, ops = anterior[j - 1], ops_ant[j - 1]
            else:
                candidatos = (
                    (anterior[j - 1] + 1, _mas(ops_ant[j - 1], sust=1)),  # substitute
                    (current[j - 1] + 1, _mas(ops_act[j - 1], ins=1)),  # insert
                    (anterior[j] + 1, _mas(ops_ant[j], borr=1)),  # delete
                )
                coste, ops = min(candidatos, key=lambda c: c[0])
            current.append(coste)
            ops_act.append(ops)
        anterior, ops_ant = current, ops_act

    sust, ins, borr = ops_ant[-1]
    return WerResult((sust + ins + borr) / len(ref), sust, ins, borr, len(ref))


def _mas(ops: tuple[int, int, int], *, sust: int = 0, ins: int = 0, borr: int = 0):
    return (ops[0] + sust, ops[1] + ins, ops[2] + borr)
