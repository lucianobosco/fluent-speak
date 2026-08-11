"""Tests for the fidelity metric. It is the foundation of the benchmark: if this
is wrong, everything else is measuring smoke."""

from __future__ import annotations

import pytest

from fluent_speak.benchmark.wer import normalize, word_error_rate


def test_identical_texts_have_no_error() -> None:
    assert word_error_rate("hola que tal", "hola que tal").wer == 0.0


def test_punctuation_and_case_are_not_errors() -> None:
    assert word_error_rate("hola que tal", "¡HOLA, qué tal!").wer == 0.0


def test_accents_are_not_errors_by_default() -> None:
    """Whisper accents words differently depending on the context, and that is not
    a transcription mistake."""
    assert word_error_rate("mira que fácil", "mirá que facil").wer == 0.0
    assert word_error_rate("mira", "mirá", strip_accents=False).wer == 1.0


@pytest.mark.parametrize(
    ("referencia", "hipotesis", "esperado"),
    [
        ("hola que tal", "hola que va", 1 / 3),  # one substitution
        ("hola que tal", "hola que tal amigo", 1 / 3),  # one insertion
        ("hola que tal", "que tal", 1 / 3),  # one deletion
        ("uno dos tres cuatro", "uno dos", 2 / 4),  # two deletions
    ],
)
def test_error_is_measured_against_the_reference(referencia, hipotesis, esperado) -> None:
    assert word_error_rate(referencia, hipotesis).wer == pytest.approx(esperado)


def test_the_breakdown_says_what_went_wrong() -> None:
    r = word_error_rate("uno dos tres", "uno cuatro tres cinco")

    assert (r.substitutions, r.insertions, r.deletions) == (1, 1, 0)
    assert r.reference_words == 3
    assert r.hits == 2


def test_the_real_case_that_started_this() -> None:
    """The synthetic voice pronounced "Python" the Spanish way and it came out as "país"."""
    r = word_error_rate(
        "explicame que es una lista por comprension en python",
        "explicame que es una lista por comprension en pais",
    )

    assert r.substitutions == 1
    assert r.wer == pytest.approx(1 / 9)


def test_empty_reference() -> None:
    assert word_error_rate("", "").wer == 0.0
    assert word_error_rate("", "inventó algo").wer == 1.0


def test_transcribing_nothing_is_a_total_miss() -> None:
    assert word_error_rate("hola que tal", "").wer == 1.0


def test_normalize_collapses_whitespace() -> None:
    assert normalize("  hola   que\ttal \n") == "hola que tal"
