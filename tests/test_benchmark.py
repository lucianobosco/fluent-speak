"""Tests for the benchmark harness: loading the samples and the decision rule.

Measuring for real needs models and a GPU; what is tested here is that the rule
picks correctly and that each sample is paired with its own transcription.
"""

from __future__ import annotations

import wave

import numpy as np
import pytest

from fluent_speak.benchmark.dataset import load_openslr, total_duration_s
from fluent_speak.benchmark.runner import ComboResult, pick_winner


def escribir_wav(ruta, segundos=1.0):
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(16000 * segundos), dtype=np.int16).tobytes())


@pytest.fixture
def corpus(tmp_path):
    """Three entries in the index, but only two with a file: the third one does not exist."""
    audio = tmp_path / "audio"
    audio.mkdir()
    escribir_wav(audio / "uno.wav", 2.0)
    escribir_wav(audio / "dos.wav", 3.0)

    index = tmp_path / "index.tsv"
    index.write_text(
        "uno\tprimera frase\ndos\tsegunda frase\ntres\tfrase sin audio\n", encoding="utf-8"
    )
    return audio, index


def test_samples_are_paired_with_their_reference(corpus) -> None:
    samples = load_openslr(*corpus)

    assert {m.id: m.reference for m in samples} == {
        "uno": "primera frase",
        "dos": "segunda frase",
    }


def test_entries_without_audio_are_skipped(corpus) -> None:
    """The index lists more rows than there are files; measuring against audio that
    does not exist is worthless."""
    assert len(load_openslr(*corpus)) == 2


def test_the_sample_is_stable_across_runs(corpus) -> None:
    a = load_openslr(*corpus, limit=1)
    b = load_openslr(*corpus, limit=1)

    assert [m.id for m in a] == [m.id for m in b]


def test_duration_adds_up(corpus) -> None:
    assert total_duration_s(load_openslr(*corpus)) == pytest.approx(5.0)


# ─── The decision rule ───────────────────────────────────────────────


def result(model, wer, elapsed, audio=100.0, error=None):
    return ComboResult(
        model, "cuda", "float16", wer=wer, samples=10, audio_s=audio, elapsed_s=elapsed, error=error
    )


def test_the_fastest_among_the_accurate_ones_wins() -> None:
    winner, _ = pick_winner(
        [
            result("preciso-lento", 0.02, 50),
            result("preciso-rapido", 0.06, 10),
            result("veloz-impreciso", 0.30, 2),
        ]
    )

    assert winner.model == "preciso-rapido"


def test_speed_never_beats_the_error_ceiling() -> None:
    """Fast but transcribing badly is useless: that was the explicit requirement."""
    winner, reason = pick_winner([result("basura-veloz", 0.35, 1)], max_wer=0.10)

    assert winner is None
    assert "35" in reason or "Ninguna" in reason


def test_when_nobody_qualifies_it_says_so_instead_of_choosing() -> None:
    winner, reason = pick_winner([result("a", 0.15, 5), result("b", 0.20, 2)], max_wer=0.10)

    assert winner is None
    assert "15" in reason  # it names the most accurate one as a hint


def test_failed_combinations_are_ignored() -> None:
    winner, _ = pick_winner([result("roto", 0.0, 1, error="sin VRAM"), result("bueno", 0.05, 20)])

    assert winner.model == "bueno"


def test_without_any_result_it_does_not_invent_one() -> None:
    winner, reason = pick_winner([])

    assert winner is None
    assert "managed to run" in reason


def test_the_threshold_changes_the_answer() -> None:
    results = [result("fiel", 0.02, 50), result("rapido", 0.06, 10)]

    assert pick_winner(results, max_wer=0.10)[0].model == "rapido"
    assert pick_winner(results, max_wer=0.03)[0].model == "fiel"
