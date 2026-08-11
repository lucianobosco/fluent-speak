"""Box 3 tests with fake engines: what is under test is the wiring, not the synthesis."""

from __future__ import annotations

import pytest

from fluent_speak.voice import Speech, Voice, VoiceConfig, build, pcm_to_wav


class MotorFalso:
    """Returns whatever audio it is given and records what was asked of it."""

    name = "falso"

    def __init__(self, audio: bytes | None = None, first: float = 0.05):
        self.audio = audio if audio is not None else pcm_to_wav(b"\x00\x00" * 22050, 22050)
        self.first = first
        self.said: list[str] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def synthesize(self, text: str) -> Speech:
        self.said.append(text)
        return Speech(
            audio=self.audio,
            format="wav",
            sample_rate=22050,
            first_chunk_s=self.first,
            elapsed_s=self.first + 0.1,
        )


@pytest.fixture
def engine() -> MotorFalso:
    return MotorFalso()


async def test_it_returns_audio(engine) -> None:
    speech = await Voice(engine=engine).say("hola que tal")

    assert speech.audio
    assert speech.format == "wav"
    assert engine.said == ["hola que tal"]


async def test_empty_text_gives_empty_audio_instead_of_failing(engine) -> None:
    """The reasoning model sometimes answers nothing at all; that is not an error."""
    speech = await Voice(engine=engine).say("   ")

    assert speech.empty
    assert engine.said == []


async def test_duration_is_read_from_the_generated_wav(engine) -> None:
    speech = await Voice(engine=engine).say("hola")

    assert speech.duration_s == pytest.approx(1.0)


async def test_speed_ratio_compares_audio_with_time(engine) -> None:
    speech = await Voice(engine=engine).say("hola")

    # One second of audio in 0.15 s of processing
    assert speech.speed_ratio == pytest.approx(1 / 0.15, rel=0.01)


async def test_warm_up_loads_the_engine(engine) -> None:
    v = Voice(engine=engine)
    assert not engine.loaded

    v.warm_up()

    assert engine.loaded


# ─── Diagnostics ─────────────────────────────────────────────────────


async def test_attempts_are_counted(engine) -> None:
    v = Voice(engine=engine)

    await v.say("uno")
    await v.say("dos")

    assert v.diagnostics.total == 2
    assert v.diagnostics.failed == 0
    assert v.diagnostics.total_chars == len("uno") + len("dos")


async def test_first_chunk_is_averaged(engine) -> None:
    """This is the metric that matters while talking: how long until you hear something."""
    v = Voice(engine=MotorFalso(first=0.2))

    await v.say("uno")
    await v.say("dos")

    assert v.diagnostics.average_first_chunk_s == pytest.approx(0.2)


async def test_failures_are_recorded_and_reraised() -> None:
    class MotorRoto(MotorFalso):
        def synthesize(self, text):
            raise RuntimeError("sin voz")

    v = Voice(engine=MotorRoto())

    with pytest.raises(RuntimeError, match="sin voz"):
        await v.say("hola")

    assert v.diagnostics.failed == 1


# ─── Engine selection ────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["piper", "edge", "xtts"])
def test_every_engine_can_be_built_without_its_dependency(name) -> None:
    """Building it must not load anything: the cost is paid in load()."""
    engine = build(VoiceConfig(engine=name))

    assert engine.name == name


def test_an_unknown_engine_says_which_ones_exist() -> None:
    with pytest.raises(ValueError, match="piper"):
        build(VoiceConfig(engine="inventado"))


# ─── Configuration ───────────────────────────────────────────────────


def test_config_round_trips_through_toml(tmp_path) -> None:
    from fluent_speak.voice import VoiceConfig as VC

    file_ = tmp_path / "voice.toml"
    file_.write_text('[voice]\nengine = "edge"\nvoice = "es-AR-ElenaNeural"\nspeed = 1.2\n')

    cfg = VC.load(file_)

    assert (cfg.engine, cfg.voice, cfg.speed) == ("edge", "es-AR-ElenaNeural", 1.2)


def test_unknown_keys_do_not_break_the_config(tmp_path) -> None:
    file_ = tmp_path / "voice.toml"
    file_.write_text('[voice]\nengine = "piper"\nopcion_vieja = 3\n')

    assert VoiceConfig.load(file_).engine == "piper"


def test_a_missing_file_gives_defaults(tmp_path) -> None:
    assert VoiceConfig.load(tmp_path / "no-existe.toml").engine == "piper"
