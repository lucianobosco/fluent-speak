"""Tests de la caja 3 con motores de mentira: se prueba el cableado, no la síntesis."""

from __future__ import annotations

import pytest

from fluent_speak.voice import Speech, Voice, VoiceConfig, build, pcm_to_wav


class MotorFalso:
    """Devuelve el audio que se le diga y anota qué le pidieron."""

    name = "falso"

    def __init__(self, audio: bytes | None = None, primero: float = 0.05):
        self.audio = audio if audio is not None else pcm_to_wav(b"\x00\x00" * 22050, 22050)
        self.primero = primero
        self.dicho: list[str] = []
        self.cargado = False

    def load(self) -> None:
        self.cargado = True

    def synthesize(self, text: str) -> Speech:
        self.dicho.append(text)
        return Speech(
            audio=self.audio,
            format="wav",
            sample_rate=22050,
            first_chunk_s=self.primero,
            elapsed_s=self.primero + 0.1,
        )


@pytest.fixture
def motor() -> MotorFalso:
    return MotorFalso()


async def test_it_returns_audio(motor):
    habla = await Voice(engine=motor).say("hola que tal")

    assert habla.audio
    assert habla.format == "wav"
    assert motor.dicho == ["hola que tal"]


async def test_empty_text_gives_empty_audio_instead_of_failing(motor):
    """El modelo que razona a veces no contesta nada; eso no es un error."""
    habla = await Voice(engine=motor).say("   ")

    assert habla.empty
    assert motor.dicho == []


async def test_duration_is_read_from_the_generated_wav(motor):
    habla = await Voice(engine=motor).say("hola")

    assert habla.duration_s == pytest.approx(1.0)


async def test_speed_ratio_compares_audio_with_time(motor):
    habla = await Voice(engine=motor).say("hola")

    # Un segundo de audio en 0,15 s de proceso
    assert habla.speed_ratio == pytest.approx(1 / 0.15, rel=0.01)


async def test_warm_up_loads_the_engine(motor):
    v = Voice(engine=motor)
    assert not motor.cargado

    v.warm_up()

    assert motor.cargado


# ─── Diagnóstico ─────────────────────────────────────────────────────


async def test_attempts_are_counted(motor):
    v = Voice(engine=motor)

    await v.say("una")
    await v.say("dos")

    assert v.diagnostics.total == 2
    assert v.diagnostics.failed == 0
    assert v.diagnostics.total_chars == len("una") + len("dos")


async def test_first_chunk_is_averaged(motor):
    """Es la medida que importa al conversar: cuánto tardás en oír algo."""
    v = Voice(engine=MotorFalso(primero=0.2))

    await v.say("una")
    await v.say("dos")

    assert v.diagnostics.average_first_chunk_s == pytest.approx(0.2)


async def test_failures_are_recorded_and_reraised():
    class MotorRoto(MotorFalso):
        def synthesize(self, text):
            raise RuntimeError("sin voz")

    v = Voice(engine=MotorRoto())

    with pytest.raises(RuntimeError, match="sin voz"):
        await v.say("hola")

    assert v.diagnostics.failed == 1


# ─── Selección de motor ──────────────────────────────────────────────


@pytest.mark.parametrize("nombre", ["piper", "edge", "xtts"])
def test_every_engine_can_be_built_without_its_dependency(nombre):
    """Construirlo no debe cargar nada: el coste se paga en load()."""
    motor = build(VoiceConfig(engine=nombre))

    assert motor.name == nombre


def test_an_unknown_engine_says_which_ones_exist():
    with pytest.raises(ValueError, match="piper"):
        build(VoiceConfig(engine="inventado"))


# ─── Configuración ───────────────────────────────────────────────────


def test_config_round_trips_through_toml(tmp_path):
    from fluent_speak.voice import VoiceConfig as VC

    fichero = tmp_path / "voz.toml"
    fichero.write_text('[voice]\nengine = "edge"\nvoice = "es-AR-ElenaNeural"\nspeed = 1.2\n')

    cfg = VC.load(fichero)

    assert (cfg.engine, cfg.voice, cfg.speed) == ("edge", "es-AR-ElenaNeural", 1.2)


def test_unknown_keys_do_not_break_the_config(tmp_path):
    fichero = tmp_path / "voz.toml"
    fichero.write_text('[voice]\nengine = "piper"\nopcion_vieja = 3\n')

    assert VoiceConfig.load(fichero).engine == "piper"


def test_a_missing_file_gives_defaults(tmp_path):
    assert VoiceConfig.load(tmp_path / "no-existe.toml").engine == "piper"
