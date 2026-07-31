"""Tests de la caja 4. Sin GPU, sin red y sin modelos: el motor va doblado."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from fluent_speak.benchmark.brain_runner import BrainResult, pick_winner
from fluent_speak.brain import (
    Brain,
    BrainConfig,
    Message,
    has_emoji,
    has_markdown,
    is_speakable,
    looks_spanish,
    sentence_buffer,
    split_sentences,
)
from fluent_speak.brain.diagnostics import Attempt, Diagnostics


class FakeEngine:
    """Motor de mentira: suelta trozos fijos y se acuerda de lo que le pidieron."""

    name = "fake"

    def __init__(self, chunks: list[str] | None = None, error: Exception | None = None) -> None:
        self.chunks = chunks if chunks is not None else ["Hola. ", "¿Cómo va?"]
        self.error = error
        self.recibido: list[Message] = []
        self.cargado = False

    def stream(self, messages: list[Message]) -> Iterator[str]:
        self.recibido = list(messages)
        if self.error:
            raise self.error
        yield from self.chunks

    def load(self) -> None:
        self.cargado = True

    def list_models(self) -> list[str]:
        return ["fake:1b"]


# ── Cortar en frases ────────────────────────────────────────────────


def test_split_sentences_separa_por_puntuacion():
    assert split_sentences("Uno. Dos! ¿Tres?") == ["Uno.", "Dos!", "¿Tres?"]


def test_split_sentences_no_corta_en_decimales():
    assert split_sentences("Tarda 2.5 segundos.") == ["Tarda 2.5 segundos."]


def test_split_sentences_no_corta_en_abreviaturas():
    assert split_sentences("Mirá el ticket, etc. Después vemos.") == [
        "Mirá el ticket, etc. Después vemos."
    ]


def test_split_sentences_devuelve_la_cola_sin_puntuacion():
    assert split_sentences("Frase entera. A medio escribir") == [
        "Frase entera.",
        "A medio escribir",
    ]


def test_sentence_buffer_suelta_en_cuanto_hay_frase():
    alimentar = sentence_buffer()
    assert alimentar("Hola") == []
    assert alimentar(", ¿cómo") == []
    # La frase sale en el trozo que trae el cierre, no al final del flujo
    assert alimentar(" va? Todo") == ["Hola, ¿cómo va?"]
    assert alimentar(None) == ["Todo"]


def test_sentence_buffer_cerrar_sin_nada_pendiente_no_devuelve_nada():
    alimentar = sentence_buffer()
    assert alimentar("Listo.") == ["Listo."]
    assert alimentar(None) == []


# ── Que se pueda pronunciar ─────────────────────────────────────────


@pytest.mark.parametrize(
    "texto",
    [
        "```python\nprint()\n```",
        "- primero\n- segundo",
        "1. primero\n2. segundo",
        "## Título",
        "Esto es **importante**",
        "Usá `git rebase`",
        "Mirá [la doc](http://x.com)",
    ],
)
def test_has_markdown_caza_lo_que_no_se_puede_pronunciar(texto):
    assert has_markdown(texto)


def test_has_markdown_no_se_confunde_con_texto_normal():
    assert not has_markdown("Mirá el ticket del backlog, creo que está mal estimado.")


def test_has_emoji():
    assert has_emoji("Listo 🚀")
    assert not has_emoji("Listo, quedó andando.")


def test_looks_spanish_distingue_castellano_de_ingles():
    assert looks_spanish("Fijate que el deploy no levantó por una variable.")
    assert not looks_spanish("You would have to check the logs and the config with that.")


def test_is_speakable_acepta_una_respuesta_normal():
    pasa, motivos = is_speakable("Mirá los logs del deploy. Ahí suele estar la pista.")
    assert pasa and motivos == []


def test_is_speakable_acumula_todos_los_motivos():
    pasa, motivos = is_speakable("- uno\n- dos 🚀")
    assert not pasa
    assert "markdown" in motivos and "emojis" in motivos


def test_is_speakable_rechaza_lo_vacio():
    # Un modelo que gastó su presupuesto razonando devuelve esto
    pasa, motivos = is_speakable("   ")
    assert not pasa and motivos == ["vacía"]


def test_is_speakable_rechaza_lo_largo():
    pasa, motivos = is_speakable("Una. Dos. Tres. Cuatro.")
    assert not pasa and "demasiado larga" in motivos


# ── La caja ─────────────────────────────────────────────────────────


async def test_think_devuelve_la_respuesta_entera():
    cerebro = Brain(BrainConfig(), engine=FakeEngine(["Todo ", "bien."]))
    respuesta = await cerebro.think("¿cómo va?")
    assert respuesta.text == "Todo bien."


async def test_think_con_texto_vacio_no_llama_al_motor():
    motor = FakeEngine()
    cerebro = Brain(BrainConfig(), engine=motor)
    respuesta = await cerebro.think("   ")
    assert respuesta.empty
    assert motor.recibido == []


async def test_el_prompt_del_sistema_va_siempre_delante():
    motor = FakeEngine()
    cerebro = Brain(BrainConfig(system_prompt="sé breve"), engine=motor)
    await cerebro.think("hola")
    assert motor.recibido[0] == Message("system", "sé breve")
    assert motor.recibido[-1] == Message("user", "hola")


async def test_recuerda_los_turnos_anteriores():
    motor = FakeEngine(["ajá."])
    cerebro = Brain(BrainConfig(), engine=motor)
    await cerebro.think("primero")
    await cerebro.think("segundo")
    # El primero es el prompt del sistema; detrás, el turno viejo y el nuevo
    assert [m.content for m in motor.recibido[1:]] == ["primero", "ajá.", "segundo"]


async def test_el_historial_se_recorta_por_los_mas_viejos():
    motor = FakeEngine(["ok."])
    cerebro = Brain(BrainConfig(history_turns=2), engine=motor)
    for i in range(5):
        await cerebro.think(f"turno {i}")
    # Dos intercambios = cuatro mensajes, y son los últimos
    assert len(cerebro.history) == 4
    assert cerebro.history[0].content == "turno 3"


async def test_recortar_no_se_lleva_el_prompt_del_sistema():
    motor = FakeEngine(["ok."])
    cerebro = Brain(BrainConfig(history_turns=1, system_prompt="sé breve"), engine=motor)
    for i in range(4):
        await cerebro.think(f"turno {i}")
    assert motor.recibido[0] == Message("system", "sé breve")


async def test_forget_borra_el_historial_y_deja_la_configuracion():
    cerebro = Brain(BrainConfig(model="x"), engine=FakeEngine())
    await cerebro.think("hola")
    cerebro.forget()
    assert cerebro.history == []
    assert cerebro.config.model == "x"


async def test_think_aloud_va_soltando_frases_enteras():
    motor = FakeEngine(["Mirá los logs. ", "Ahí está la ", "pista."])
    cerebro = Brain(BrainConfig(), engine=motor)
    frases = [f async for f in cerebro.think_aloud("no anda")]
    assert frases == ["Mirá los logs.", "Ahí está la pista."]


async def test_think_aloud_tambien_recuerda_el_turno():
    cerebro = Brain(BrainConfig(), engine=FakeEngine(["Listo."]))
    _ = [f async for f in cerebro.think_aloud("dale")]
    assert [m.content for m in cerebro.history] == ["dale", "Listo."]


async def test_un_motor_que_falla_queda_anotado_y_propaga():
    cerebro = Brain(BrainConfig(), engine=FakeEngine(error=RuntimeError("sin GPU")))
    with pytest.raises(RuntimeError):
        await cerebro.think("hola")
    assert cerebro.diagnostics.failed == 1


async def test_warm_up_carga_el_motor():
    motor = FakeEngine()
    Brain(BrainConfig(), engine=motor).warm_up()
    assert motor.cargado


# ── Diagnóstico ─────────────────────────────────────────────────────


def test_la_mediana_no_se_deja_teñir_por_un_turno_lento():
    d = Diagnostics()
    for t in (0.4, 0.5, 0.6, 30.0):  # el último, el modelo cargando
        d.record(Attempt(10, 20, t, t))
    assert d.median_first_sentence_s == pytest.approx(0.55)
    assert d.worst_first_sentence_s == 30.0


def test_los_turnos_fallidos_no_cuentan_para_los_tiempos():
    d = Diagnostics()
    d.record(Attempt(10, 20, 0.5, 0.5))
    d.record(Attempt(10, 0, 0.0, 0.0, error="se cayó"))
    assert d.median_first_sentence_s == 0.5
    assert d.failed == 1


def test_reset_deja_el_diagnostico_en_cero():
    d = Diagnostics()
    d.record(Attempt(10, 20, 0.5, 0.5, tokens=7))
    d.reset()
    assert d.total == 0 and d.total_tokens == 0 and not d.history


# ── La regla de decisión ────────────────────────────────────────────


def _resultado(nombre, *, s=0.5, disc=1.0, wer=0.0, vram=1000):
    return BrainResult(
        model=nombre,
        first_sentence_median_s=s,
        discipline=disc,
        speakable_wer=wer,
        vram_mb=vram,
        turns=8,
    )


def test_gana_el_mas_rapido_de_los_que_pasan_los_filtros():
    ganador, _ = pick_winner([_resultado("lento", s=0.9), _resultado("rapido", s=0.4)])
    assert ganador.model == "rapido"


def test_a_igual_espera_gana_el_que_menos_vram_ocupa():
    ganador, _ = pick_winner(
        [_resultado("grande", s=0.5, vram=9000), _resultado("chico", s=0.5, vram=3000)]
    )
    assert ganador.model == "chico"


def test_se_descarta_el_que_tarda_de_mas_aunque_sea_disciplinado():
    ganador, motivo = pick_winner([_resultado("lento", s=2.0)])
    assert ganador is None and "2.00s" in motivo


def test_se_descarta_el_indisciplinado_aunque_sea_el_mas_rapido():
    ganador, _ = pick_winner([_resultado("suelto", s=0.1, disc=0.5), _resultado("formal", s=0.8)])
    assert ganador.model == "formal"


def test_se_descarta_el_que_no_se_puede_decir():
    ganador, _ = pick_winner([_resultado("ilegible", s=0.1, wer=0.30), _resultado("claro", s=0.8)])
    assert ganador.model == "claro"


def test_si_no_clasifica_ninguno_se_dice_en_que_falla_cada_uno():
    ganador, motivo = pick_winner([_resultado("a", s=3.0), _resultado("b", disc=0.2)])
    assert ganador is None
    assert "a (3.00s)" in motivo and "20% de disciplina" in motivo


def test_los_modelos_que_fallaron_no_se_cuelan_como_ganadores():
    roto = BrainResult(model="roto", error="ConnectError", turns=0)
    ganador, _ = pick_winner([roto, _resultado("bueno")])
    assert ganador.model == "bueno"


def test_sin_nada_medido_no_hay_ganador():
    ganador, motivo = pick_winner([])
    assert ganador is None and "Ningún modelo" in motivo


# ── Configuración ───────────────────────────────────────────────────


def test_config_ignora_claves_desconocidas():
    c = BrainConfig.from_dict({"model": "x", "inventada": 1})
    assert c.model == "x"


def test_config_sin_fichero_cae_a_los_valores_por_defecto():
    assert BrainConfig.load("no/existe.toml").engine == "ollama"


def test_la_variable_de_entorno_manda_sobre_el_fichero(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://otro:1234")
    assert BrainConfig(host="http://ollama:11434").host == "http://otro:1234"
