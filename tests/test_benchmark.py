"""Tests del banco de pruebas: la carga de muestras y la regla de decisión.

Medir de verdad necesita modelos y GPU; lo que se prueba aquí es que la regla
elige bien y que las muestras se emparejan con su transcripción.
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
    """Tres audios, pero solo dos con fichero: el tercero está en el índice y no existe."""
    audio = tmp_path / "audio"
    audio.mkdir()
    escribir_wav(audio / "uno.wav", 2.0)
    escribir_wav(audio / "dos.wav", 3.0)

    indice = tmp_path / "index.tsv"
    indice.write_text(
        "uno\tprimera frase\ndos\tsegunda frase\ntres\tfrase sin audio\n", encoding="utf-8"
    )
    return audio, indice


def test_samples_are_paired_with_their_reference(corpus):
    muestras = load_openslr(*corpus)

    assert {m.id: m.reference for m in muestras} == {
        "uno": "primera frase",
        "dos": "segunda frase",
    }


def test_entries_without_audio_are_skipped(corpus):
    """El índice trae más filas que ficheros; medir sobre audio inexistente no vale."""
    assert len(load_openslr(*corpus)) == 2


def test_the_sample_is_stable_across_runs(corpus):
    a = load_openslr(*corpus, limit=1)
    b = load_openslr(*corpus, limit=1)

    assert [m.id for m in a] == [m.id for m in b]


def test_duration_adds_up(corpus):
    assert total_duration_s(load_openslr(*corpus)) == pytest.approx(5.0)


# ─── La regla de decisión ────────────────────────────────────────────


def resultado(model, wer, elapsed, audio=100.0, error=None):
    return ComboResult(
        model, "cuda", "float16", wer=wer, samples=10, audio_s=audio, elapsed_s=elapsed, error=error
    )


def test_the_fastest_among_the_accurate_ones_wins():
    ganador, _ = pick_winner(
        [
            resultado("preciso-lento", 0.02, 50),
            resultado("preciso-rapido", 0.06, 10),
            resultado("veloz-impreciso", 0.30, 2),
        ]
    )

    assert ganador.model == "preciso-rapido"


def test_speed_never_beats_the_error_ceiling():
    """Rápido pero transcribiendo mal no sirve: era el requisito explícito."""
    ganador, motivo = pick_winner([resultado("basura-veloz", 0.35, 1)], max_wer=0.10)

    assert ganador is None
    assert "35" in motivo or "Ninguna" in motivo


def test_when_nobody_qualifies_it_says_so_instead_of_choosing():
    ganador, motivo = pick_winner(
        [resultado("a", 0.15, 5), resultado("b", 0.20, 2)], max_wer=0.10
    )

    assert ganador is None
    assert "15" in motivo  # nombra la más fiel para orientar


def test_failed_combinations_are_ignored():
    ganador, _ = pick_winner(
        [resultado("roto", 0.0, 1, error="sin VRAM"), resultado("bueno", 0.05, 20)]
    )

    assert ganador.model == "bueno"


def test_without_any_result_it_does_not_invent_one():
    ganador, motivo = pick_winner([])

    assert ganador is None
    assert "ejecutarse" in motivo


def test_the_threshold_changes_the_answer():
    resultados = [resultado("fiel", 0.02, 50), resultado("rapido", 0.06, 10)]

    assert pick_winner(resultados, max_wer=0.10)[0].model == "rapido"
    assert pick_winner(resultados, max_wer=0.03)[0].model == "fiel"
