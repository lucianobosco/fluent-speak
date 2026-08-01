"""Simulator tests. No models and no channel: only the pure decisions."""

from __future__ import annotations

from fluent_speak.simulator import closes


def test_the_phrase_with_a_name_after_it_closes():
    assert closes("IDEA ELEGIDA: monitoreo remoto de equipos médicos", "IDEA ELEGIDA")


def test_it_closes_mid_paragraph_too():
    # Nobody says the phrase on its own line: it comes after the reasoning
    assert closes(
        "Después de darle vueltas me quedo con esto. IDEA ELEGIDA: banco de "
        "pruebas de iluminación, que paga el arquitecto.",
        "IDEA ELEGIDA",
    )


def test_the_phrase_with_nothing_after_it_does_not_close():
    # The turn that cost a whole run: it recites the four facts as things to be
    # defined and finishes with the phrase, having decided nothing
    dijo = (
        "También será importante definir claramente quién paga, cuánto, por qué no "
        "resuelve algo barato existente, y qué parte necesita electrónica además de "
        "programar en nuestra IDEA ELEGIDA:."
    )
    assert not closes(dijo, "IDEA ELEGIDA")


def test_a_turn_without_the_phrase_does_not_close():
    assert not closes("Habría que ver quién paga por esto antes de seguir.", "IDEA ELEGIDA")


def test_with_no_phrase_configured_nothing_ever_closes():
    # An empty closing phrase turns the feature off: it must never fire
    assert not closes("IDEA ELEGIDA: la que sea", "")


def test_the_match_ignores_case():
    assert closes("idea elegida: monitoreo de equipos médicos en hospitales", "IDEA ELEGIDA")
