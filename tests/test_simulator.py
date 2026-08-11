"""Simulator tests. No models and no channel: only the pure decisions."""

from __future__ import annotations

from fluent_speak.simulator import FRAMING, NUDGES, PANEL, PROFILES, closes


def test_the_phrase_with_a_name_after_it_closes() -> None:
    assert closes("IDEA ELEGIDA: monitoreo remoto de equipos médicos", "IDEA ELEGIDA")


def test_it_closes_mid_paragraph_too() -> None:
    # Nobody says the phrase on its own line: it comes after the reasoning
    assert closes(
        "Después de darle vueltas me quedo con esto. IDEA ELEGIDA: banco de "
        "pruebas de iluminación, que paga el arquitecto.",
        "IDEA ELEGIDA",
    )


def test_the_phrase_with_nothing_after_it_does_not_close() -> None:
    # The turn that cost a whole run: it recites the four facts as things to be
    # defined and finishes with the phrase, having decided nothing
    said = (
        "También será importante definir claramente quién paga, cuánto, por qué no "
        "resuelve algo barato existente, y qué parte necesita electrónica además de "
        "programar en nuestra IDEA ELEGIDA:."
    )
    assert not closes(said, "IDEA ELEGIDA")


def test_a_turn_without_the_phrase_does_not_close() -> None:
    assert not closes("Habría que ver quién paga por esto antes de seguir.", "IDEA ELEGIDA")


def test_with_no_phrase_configured_nothing_ever_closes() -> None:
    # An empty closing phrase turns the feature off: it must never fire
    assert not closes("IDEA ELEGIDA: la que sea", "")


def test_the_match_ignores_case() -> None:
    assert closes("idea elegida: monitoreo de equipos médicos en hospitales", "IDEA ELEGIDA")


def test_the_phrase_in_quotes_is_a_mention_and_does_not_close() -> None:
    # It ended a 47-turn run: the turn says the opposite of closing, and the
    # phrase went through because there was text after it
    said = (
        "Tengo que pensar bien qué hacer después de esto porque ahora mismo todavía "
        'falta mucho trabajo antes de poder decir "IDEA ELEGIDA:", pero creo que '
        "hemos dado algunos pasos importantes hacia adelante."
    )
    assert not closes(said, "IDEA ELEGIDA")


def test_spanish_quotes_count_as_quotes_too() -> None:
    assert not closes(
        "Todavía no podemos decir «IDEA ELEGIDA» con lo poco que tenemos", "IDEA ELEGIDA"
    )


# ─── The spoken prompts ──────────────────────────────────────────────
#
# Everything in this project is written in English except what is spoken: the
# framing, the profiles and the nudges are fed to a model that has to answer in
# Rioplatense Spanish, and the benchmark numbers were measured with these exact
# words. A find-and-replace over identifiers once swept through them and turned
# «volvé al tema» into «volvé al topic», which no reviewer would catch in a diff
# full of legitimate renames. These tests are what catches it.


def test_the_framing_takes_exactly_two_placeholders() -> None:
    """A renamed placeholder makes .format() raise at the first conversation."""
    import string

    fields = {name for _, name, _, _ in string.Formatter().parse(FRAMING) if name}

    assert fields == {"persona", "topic"}


def test_the_framing_still_asks_for_rioplatense() -> None:
    # The one instruction that decides the language of every reply
    assert "castellano rioplatense" in FRAMING
    assert "«{topic}»" in FRAMING


def test_every_spoken_prompt_is_still_spanish() -> None:
    """Spanish spelling in every prompt the model reads.

    Not a language detector: an accent, an ñ or an opening ¿/¡ is something an
    accidental English substitution removes and never adds.
    """
    spoken = [FRAMING, *PROFILES.values(), *NUDGES]

    for text in spoken:
        assert any(ch in text for ch in "áéíóúñ¿¡"), text[:60]


def test_the_default_panel_names_profiles_that_exist() -> None:
    """A typo here is four agents with no persona at all, and a silent one."""
    assert all(name in PROFILES for name in PANEL)
