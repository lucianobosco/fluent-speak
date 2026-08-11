"""The adapters: the only code that talks to a third-party SDK.

None of those SDKs is installed here, and that is the point. Every adapter imports
its dependency **inside** a method, so the whole suite runs with no torch, no GPU,
no models and no network — and these tests are what proves that lazy import is
still lazy. An adapter that imports its SDK at module scope breaks the slim Docker
image and the suite for everyone, and CI asserts torch is absent for the same
reason.

The SDKs are stood in for by modules injected into `sys.modules`, so what is under
test is the translation between this project's types and theirs.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fluent_speak.brain import BrainConfig
from fluent_speak.brain import engines as brain_engines
from fluent_speak.transcriber import TranscriberConfig
from fluent_speak.transcriber.engine import FasterWhisperEngine
from fluent_speak.voice import VoiceConfig
from fluent_speak.voice import engines as voice_engines


def _module(name: str, **members: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in members.items():
        setattr(mod, key, value)
    return mod


@pytest.fixture
def missing(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Make an import fail, the way it fails on a machine without the extra."""

    def hide(*names: str) -> None:
        import builtins

        real = builtins.__import__

        def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
            if name in names:
                raise ImportError(name)
            return real(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded)

    return hide


# ── Choosing an engine ──────────────────────────────────────────────


@pytest.mark.parametrize("name", ["piper", "edge", "xtts"])
def test_every_voice_engine_is_built_without_loading_anything(name: str) -> None:
    """Building must name a concrete class and pay nothing: load() is the cost."""
    assert voice_engines.build(VoiceConfig(engine=name)).name == name


def test_an_unknown_voice_engine_lists_the_ones_that_exist() -> None:
    with pytest.raises(ValueError, match="piper"):
        voice_engines.build(VoiceConfig(engine="inventado"))


def test_the_reasoning_engine_is_built_without_loading_anything() -> None:
    assert brain_engines.build(BrainConfig(engine="ollama")).name == "ollama"


def test_an_unknown_reasoning_engine_lists_the_ones_that_exist() -> None:
    with pytest.raises(ValueError, match="ollama"):
        brain_engines.build(BrainConfig(engine="inventado"))


# ── Piper ───────────────────────────────────────────────────────────


class FakePiperVoice:
    """What `PiperVoice.load` hands back."""

    def __init__(self) -> None:
        self.config = types.SimpleNamespace(sample_rate=22050)
        self.settings: Any = None

    def synthesize_wav(self, text: str, out: Any, syn_config: Any = None) -> None:
        self.settings = syn_config
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(22050)
        out.writeframes(b"\x00\x00" * 2205)


@pytest.fixture
def piper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, list[FakePiperVoice]]:
    """A fake piper, and a voice file for it to find."""
    built: list[FakePiperVoice] = []

    class PiperVoice:
        @staticmethod
        def load(path: str) -> FakePiperVoice:
            voice = FakePiperVoice()
            built.append(voice)
            return voice

    def SynthesisConfig(**kwargs: Any) -> Any:
        return types.SimpleNamespace(**kwargs)

    monkeypatch.setitem(
        sys.modules,
        "piper",
        _module("piper", PiperVoice=PiperVoice, SynthesisConfig=SynthesisConfig),
    )
    model = tmp_path / "es_AR-daniela-high.onnx"
    model.write_bytes(b"onnx")
    return model, built


def test_piper_synthesises_a_wav(piper: tuple[Path, list[FakePiperVoice]]) -> None:
    model, _ = piper
    engine = voice_engines.build(VoiceConfig(engine="piper", voice=str(model)))

    speech = engine.synthesize("hola que tal")

    assert speech.format == "wav"
    assert speech.audio.startswith(b"RIFF")
    assert speech.sample_rate == 22050
    # It does not yield in chunks, so first audio and total time are the same
    assert speech.first_chunk_s == speech.elapsed_s


def test_piper_is_loaded_once(piper: tuple[Path, list[FakePiperVoice]]) -> None:
    model, built = piper
    engine = voice_engines.build(VoiceConfig(engine="piper", voice=str(model)))

    engine.load()
    engine.load()
    engine.synthesize("hola")

    assert len(built) == 1


def test_piper_takes_speed_as_the_inverse_length_scale(
    piper: tuple[Path, list[FakePiperVoice]],
) -> None:
    """It ignores `speed` unless it arrives as length_scale=1/speed."""
    model, built = piper
    engine = voice_engines.build(VoiceConfig(engine="piper", voice=str(model), speed=2.0))

    engine.synthesize("hola")

    assert built[0].settings.length_scale == 0.5


def test_piper_at_zero_speed_does_not_divide_by_it(
    piper: tuple[Path, list[FakePiperVoice]],
) -> None:
    model, built = piper
    engine = voice_engines.build(VoiceConfig(engine="piper", voice=str(model), speed=0))

    engine.synthesize("hola")

    assert built[0].settings.length_scale == 1.0


def test_piper_passes_the_speaker_only_when_there_is_one(
    piper: tuple[Path, list[FakePiperVoice]],
) -> None:
    # Some Piper voices carry several speakers in the same file
    model, built = piper
    voice_engines.build(VoiceConfig(engine="piper", voice=str(model), speaker=1)).synthesize("hola")
    assert built[0].settings.speaker_id == 1

    voice_engines.build(VoiceConfig(engine="piper", voice=str(model))).synthesize("hola")
    assert built[1].settings.speaker_id is None


def test_piper_without_a_voice_file_says_which_one_is_missing(
    piper: tuple[Path, list[FakePiperVoice]], tmp_path: Path
) -> None:
    engine = voice_engines.build(VoiceConfig(engine="piper", voice=str(tmp_path / "no-such.onnx")))
    with pytest.raises(RuntimeError, match="No Piper voice at"):
        engine.load()


def test_piper_not_installed_says_how_to_install_it(missing: Any) -> None:
    missing("piper")
    with pytest.raises(RuntimeError, match=r"\[piper\]"):
        voice_engines.build(VoiceConfig(engine="piper")).load()


# ── edge-tts ────────────────────────────────────────────────────────


class FakeCommunicate:
    """Streams the audio in chunks, as edge-tts does."""

    last: FakeCommunicate | None = None

    def __init__(self, text: str, voice: str, **tweaks: str) -> None:
        self.text = text
        self.voice = voice
        self.tweaks = tweaks
        FakeCommunicate.last = self

    async def stream(self) -> Any:
        # A word boundary first: it carries no audio and must not count as the
        # first chunk, or the time-to-first-audio would be a lie
        yield {"type": "WordBoundary", "offset": 0}
        yield {"type": "audio", "data": b"\xff\xf3"}
        yield {"type": "audio", "data": b"\x00\x00"}
        yield {"type": "audio", "data": b""}


@pytest.fixture
def edge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "edge_tts", _module("edge_tts", Communicate=FakeCommunicate))


def test_edge_joins_the_chunks_into_one_mp3(edge: None) -> None:
    engine = voice_engines.build(VoiceConfig(engine="edge", voice="es-AR-TomasNeural"))

    speech = engine.synthesize("hola que tal")

    assert speech.audio == b"\xff\xf3\x00\x00"
    assert speech.format == "mp3" and speech.sample_rate == 24000


def test_edge_times_the_first_chunk_before_the_last(edge: None) -> None:
    speech = voice_engines.build(VoiceConfig(engine="edge")).synthesize("hola")

    assert 0 < speech.first_chunk_s <= speech.elapsed_s


def test_edge_has_nothing_to_load(edge: None) -> None:
    """The model lives on the other side of the network."""
    assert voice_engines.build(VoiceConfig(engine="edge")).load() is None


def test_edge_takes_the_tweaks_as_relative_offsets(edge: None) -> None:
    engine = voice_engines.build(
        VoiceConfig(
            engine="edge", voice="es-AR-ElenaNeural", speed=1.2, volume_pct=-10, pitch_hz=25
        )
    )

    engine.synthesize("hola")

    assert FakeCommunicate.last is not None
    assert FakeCommunicate.last.tweaks == {
        "rate": "+20%",
        "volume": "-10%",
        "pitch": "+25Hz",
    }


def test_edge_not_installed_says_how_to_install_it(missing: Any) -> None:
    missing("edge_tts")
    with pytest.raises(RuntimeError, match=r"\[edge\]"):
        voice_engines.build(VoiceConfig(engine="edge")).synthesize("hola")


# ── XTTS ────────────────────────────────────────────────────────────


class FakeTTS:
    """Coqui's TTS object: returns a waveform of floats."""

    built: ClassVar[list[FakeTTS]] = []

    def __init__(self, model_name: str = "", progress_bar: bool = True) -> None:
        self.model_name = model_name
        self.moved_to: str | None = None
        self.asked: dict[str, Any] = {}
        self.synthesizer = types.SimpleNamespace(output_sample_rate=24000)
        FakeTTS.built.append(self)

    def to(self, device: str) -> FakeTTS:
        self.moved_to = device
        return self

    def tts(self, **kwargs: Any) -> list[float]:
        self.asked = kwargs
        # Deliberately out of range: the adapter has to clip before converting
        return [0.0, 0.5, -0.5, 2.0, -2.0]


@pytest.fixture
def xtts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    FakeTTS.built.clear()
    monkeypatch.setitem(sys.modules, "TTS", _module("TTS"))
    monkeypatch.setitem(sys.modules, "TTS.api", _module("TTS.api", TTS=FakeTTS))
    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"RIFF")
    return reference


def test_xtts_clones_the_reference_and_returns_a_wav(xtts: Path) -> None:
    engine = voice_engines.build(
        VoiceConfig(engine="xtts", voice=str(xtts), device="cpu", language="es")
    )

    speech = engine.synthesize("hola que tal")

    assert speech.format == "wav" and speech.audio.startswith(b"RIFF")
    assert speech.sample_rate == 24000
    assert FakeTTS.built[0].asked["speaker_wav"] == str(xtts)
    assert FakeTTS.built[0].asked["language"] == "es"


def test_xtts_clips_the_waveform_before_converting(xtts: Path) -> None:
    """A float outside [-1, 1] wraps around into noise once it is an int16."""
    engine = voice_engines.build(VoiceConfig(engine="xtts", voice=str(xtts), device="cpu"))

    speech = engine.synthesize("hola")

    import struct

    samples = struct.unpack("<5h", speech.audio[-10:])
    assert max(samples) == 32767 and min(samples) == -32767


def test_xtts_has_nothing_to_hear_until_it_finishes(xtts: Path) -> None:
    speech = voice_engines.build(
        VoiceConfig(engine="xtts", voice=str(xtts), device="cpu")
    ).synthesize("hola")

    assert speech.first_chunk_s == speech.elapsed_s


def test_xtts_is_loaded_once(xtts: Path) -> None:
    engine = voice_engines.build(VoiceConfig(engine="xtts", voice=str(xtts), device="cpu"))

    engine.load()
    engine.load()

    assert len(FakeTTS.built) == 1


def test_xtts_moves_to_the_device_it_was_given(xtts: Path) -> None:
    voice_engines.build(VoiceConfig(engine="xtts", voice=str(xtts), device="cuda")).load()
    assert FakeTTS.built[0].moved_to == "cuda"


def test_xtts_on_cpu_is_not_moved_anywhere(xtts: Path) -> None:
    voice_engines.build(VoiceConfig(engine="xtts", voice=str(xtts), device="cpu")).load()
    assert FakeTTS.built[0].moved_to is None


@pytest.mark.parametrize(("available", "expected"), [(True, "cuda"), (False, None)])
def test_xtts_on_auto_asks_torch_for_a_card(
    monkeypatch: pytest.MonkeyPatch, xtts: Path, available: bool, expected: str | None
) -> None:
    fake_torch = _module("torch", cuda=types.SimpleNamespace(is_available=lambda: available))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    voice_engines.build(VoiceConfig(engine="xtts", voice=str(xtts), device="auto")).load()

    assert FakeTTS.built[0].moved_to == expected


def test_xtts_without_a_reference_says_so(xtts: Path, tmp_path: Path) -> None:
    engine = voice_engines.build(
        VoiceConfig(engine="xtts", voice=str(tmp_path / "no-such.wav"), device="cpu")
    )
    with pytest.raises(RuntimeError, match="needs a reference WAV"):
        engine.synthesize("hola")


def test_xtts_not_installed_says_how_to_install_it(missing: Any) -> None:
    missing("TTS.api", "TTS")
    with pytest.raises(RuntimeError, match=r"\[xtts\]"):
        voice_engines.build(VoiceConfig(engine="xtts")).load()


# ── faster-whisper ──────────────────────────────────────────────────


class FakeSegment:
    def __init__(self, start: float, end: float, text: str, no_speech_prob: float = 0.0) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.no_speech_prob = no_speech_prob


class FakeWhisper:
    built: ClassVar[list[FakeWhisper]] = []

    def __init__(self, model: str, device: str = "", compute_type: str = "") -> None:
        self.model = model
        self.device = device
        self.compute_type = compute_type
        self.asked: dict[str, Any] = {}
        FakeWhisper.built.append(self)

    def transcribe(self, pcm: Any, **options: Any) -> tuple[Any, Any]:
        self.asked = options
        # A generator, as the real one returns: consuming it is what runs the
        # inference, which is why the adapter has to materialise it
        segments = (s for s in [FakeSegment(0.0, 1.0, " hola"), FakeSegment(1.0, 2.0, " qué tal")])
        return segments, types.SimpleNamespace(language="es")


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeWhisper.built.clear()
    monkeypatch.setitem(
        sys.modules, "faster_whisper", _module("faster_whisper", WhisperModel=FakeWhisper)
    )


def test_whisper_returns_the_segments_and_the_language(whisper: None) -> None:
    engine = FasterWhisperEngine(TranscriberConfig(model="small"))

    segments, language = engine.transcribe(b"pcm", "es")

    assert [s.text for s in segments] == [" hola", " qué tal"]
    assert language == "es"


def test_whisper_is_not_loaded_until_it_is_used(whisper: None) -> None:
    engine = FasterWhisperEngine(TranscriberConfig())

    assert not engine.loaded
    assert FakeWhisper.built == []

    engine.load()

    assert engine.loaded and len(FakeWhisper.built) == 1


def test_whisper_is_loaded_once(whisper: None) -> None:
    engine = FasterWhisperEngine(TranscriberConfig())
    engine.load()
    engine.load()
    engine.transcribe(b"pcm", "es")
    assert len(FakeWhisper.built) == 1


def test_whisper_gets_the_configured_model_and_precision(whisper: None) -> None:
    engine = FasterWhisperEngine(
        TranscriberConfig(model="large-v3-turbo", device="cuda", compute_type="int8_float16")
    )
    engine.load()

    built = FakeWhisper.built[0]
    assert (built.model, built.device, built.compute_type) == (
        "large-v3-turbo",
        "cuda",
        "int8_float16",
    )


def test_whisper_gets_the_three_defences_against_hallucination(whisper: None) -> None:
    """On silence Whisper does not return empty: it blurts out learned filler."""
    engine = FasterWhisperEngine(TranscriberConfig())

    engine.transcribe(b"pcm", "es")

    asked = FakeWhisper.built[0].asked
    assert asked["vad_filter"] is True
    assert asked["condition_on_previous_text"] is False
    assert asked["no_speech_threshold"] == 0.6


def test_whisper_only_gets_an_initial_prompt_when_there_is_one(whisper: None) -> None:
    FasterWhisperEngine(TranscriberConfig(initial_prompt="")).transcribe(b"pcm", "es")
    assert "initial_prompt" not in FakeWhisper.built[0].asked

    FasterWhisperEngine(TranscriberConfig(initial_prompt="Términos: bucket")).transcribe(
        b"pcm", "es"
    )
    assert FakeWhisper.built[1].asked["initial_prompt"] == "Términos: bucket"


def test_whisper_defaults_a_missing_no_speech_probability(whisper: None) -> None:
    class Bare:
        start, end, text = 0.0, 1.0, "hola"

    class Sparse(FakeWhisper):
        def transcribe(self, pcm: Any, **options: Any) -> tuple[Any, Any]:
            return iter([Bare()]), types.SimpleNamespace()

    FakeWhisper.built.clear()
    sys.modules["faster_whisper"].WhisperModel = Sparse

    segments, language = FasterWhisperEngine(TranscriberConfig()).transcribe(b"pcm", None)

    assert segments[0].no_speech_prob == 0.0
    assert language is None


def test_whisper_missing_reports_a_broken_install(missing: Any) -> None:
    # It is a core dependency, not an extra: if it is gone, the install is wrong
    missing("faster_whisper")
    with pytest.raises(RuntimeError, match="core dependency"):
        FasterWhisperEngine(TranscriberConfig()).load()


# ── Ollama ──────────────────────────────────────────────────────────


class FakeResponse:
    def __init__(self, payload: Any = None, lines: list[str] | None = None) -> None:
        self._payload = payload if payload is not None else {}
        self._lines = lines or []
        self.raised = False

    def raise_for_status(self) -> None:
        self.raised = True

    def json(self) -> Any:
        return self._payload

    def iter_lines(self) -> list[str]:
        return self._lines

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


class FakeHttpx:
    """One httpx.Client, scripted per endpoint."""

    def __init__(self, **routes: Any) -> None:
        self.routes = routes
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.gets: list[str] = []
        self.streams: list[tuple[str, dict[str, Any]]] = []
        self.kwargs: dict[str, Any] = {}

    def post(self, path: str, json: dict[str, Any] | None = None) -> FakeResponse:
        self.posts.append((path, json or {}))
        answer = self.routes.get("post")
        if isinstance(answer, Exception):
            raise answer
        return answer or FakeResponse()

    def get(self, path: str) -> FakeResponse:
        self.gets.append(path)
        answer = self.routes.get(path)
        if isinstance(answer, Exception):
            raise answer
        return answer or FakeResponse()

    def stream(self, method: str, path: str, json: dict[str, Any] | None = None) -> FakeResponse:
        self.streams.append((path, json or {}))
        return self.routes.get("stream") or FakeResponse()


@pytest.fixture
def ollama(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Give the adapter a scripted httpx and hand back the client it used."""

    def install(**routes: Any) -> FakeHttpx:
        client = FakeHttpx(**routes)

        def Client(**kwargs: Any) -> FakeHttpx:
            client.kwargs = kwargs
            return client

        monkeypatch.setitem(sys.modules, "httpx", _module("httpx", Client=Client))
        return client

    return install


def _line(content: str = "", done: bool = False, **extra: Any) -> str:
    import json as json_

    body: dict[str, Any] = {"message": {"content": content}, "done": done}
    body.update(extra)
    return json_.dumps(body)


def test_ollama_streams_only_the_content(ollama: Any) -> None:
    """The reasoning goes in `thinking` and must never reach the speaker."""
    client = ollama(
        stream=FakeResponse(
            lines=[
                _line("Hola"),
                "",  # keep-alive, not a chunk
                json_dumps_thinking := '{"message": {"thinking": "mmm"}, "done": false}',
                _line(" que tal"),
                _line(done=True),
            ]
        )
    )
    engine = brain_engines.build(BrainConfig(engine="ollama", model="llama3.1:8b"))

    out = list(engine.stream([brain_engines.Message(role="user", content="hola")]))

    assert out == ["Hola", " que tal"]
    assert json_dumps_thinking  # the thinking line yielded nothing
    assert client.streams[0][0] == "/api/chat"


def test_ollama_omits_think_so_reasoning_is_kept_apart(ollama: Any) -> None:
    """ "think": false does NOT disable it — it stops separating it."""
    client = ollama(stream=FakeResponse(lines=[_line("hola", done=True)]))
    engine = brain_engines.build(BrainConfig(engine="ollama", think=False))

    list(engine.stream([brain_engines.Message(role="user", content="hola")]))

    assert "think" not in client.streams[0][1]


def test_ollama_asks_for_thinking_when_it_is_wanted(ollama: Any) -> None:
    client = ollama(stream=FakeResponse(lines=[_line("hola", done=True)]))
    engine = brain_engines.build(BrainConfig(engine="ollama", think=True))

    list(engine.stream([brain_engines.Message(role="user", content="hola")]))

    assert client.streams[0][1]["think"] is True


def test_ollama_passes_the_sampling_options(ollama: Any) -> None:
    client = ollama(stream=FakeResponse(lines=[_line("hola", done=True)]))
    engine = brain_engines.build(
        BrainConfig(engine="ollama", temperature=0.2, max_tokens=99, model="phi4-mini")
    )

    list(engine.stream([brain_engines.Message(role="user", content="hola")]))

    body = client.streams[0][1]
    assert body["model"] == "phi4-mini"
    assert body["options"]["temperature"] == 0.2
    assert body["options"]["num_predict"] == 99
    assert body["messages"] == [{"role": "user", "content": "hola"}]


def test_ollama_raises_what_the_stream_reports(ollama: Any) -> None:
    ollama(stream=FakeResponse(lines=[json_error := '{"error": "model not found"}']))
    engine = brain_engines.build(BrainConfig(engine="ollama"))

    with pytest.raises(RuntimeError, match="model not found"):
        list(engine.stream([brain_engines.Message(role="user", content="hola")]))

    assert json_error


def test_ollama_stops_at_the_done_marker(ollama: Any) -> None:
    ollama(stream=FakeResponse(lines=[_line("uno", done=True), _line(" dos")]))
    engine = brain_engines.build(BrainConfig(engine="ollama"))

    assert list(engine.stream([brain_engines.Message(role="user", content="hola")])) == ["uno"]


def test_ollama_warms_the_model_without_generating(ollama: Any) -> None:
    # Loading an 8B model costs seconds; paying it on the first turn is what
    # makes a conversation feel broken at the start
    client = ollama()
    brain_engines.build(BrainConfig(engine="ollama", model="llama3.1:8b")).load()

    path, body = client.posts[0]
    assert path == "/api/generate"
    assert body["prompt"] == "" and body["stream"] is False


def test_the_client_is_built_once_and_points_at_the_configured_host(ollama: Any) -> None:
    client = ollama()
    engine = brain_engines.build(
        BrainConfig(engine="ollama", host="http://ollama:11434/", timeout_s=30)
    )

    engine.load()
    engine.load()

    assert client.kwargs["base_url"] == "http://ollama:11434"
    assert client.kwargs["timeout"] == 30


def test_ollama_lists_the_models_it_has(ollama: Any) -> None:
    ollama(**{"/api/tags": FakeResponse({"models": [{"name": "b"}, {"name": "a"}]})})
    engine = brain_engines.build(BrainConfig(engine="ollama"))

    assert engine.list_models() == ["a", "b"]


def test_ollama_not_answering_is_an_empty_list_not_a_crash(ollama: Any) -> None:
    ollama(**{"/api/tags": OSError("connection refused")})
    assert brain_engines.build(BrainConfig(engine="ollama")).list_models() == []


def test_vram_is_read_for_this_model_only(ollama: Any) -> None:
    """Summing whatever is loaded attributes the whole GPU to one model.

    Ollama keeps models on the card for minutes after use, so during a sweep
    several coexist and the total says nothing about any of them.
    """
    ollama(
        **{
            "/api/ps": FakeResponse(
                {
                    "models": [
                        {"name": "gemma3:12b", "size_vram": 8 * 1024 * 1024},
                        {"name": "llama3.1:8b", "size_vram": 5 * 1024 * 1024},
                    ]
                }
            )
        }
    )
    engine = brain_engines.build(BrainConfig(engine="ollama", model="llama3.1:8b"))

    assert engine.vram_mb() == 5


def test_vram_matches_a_name_that_came_back_tagged_latest(ollama: Any) -> None:
    # Ollama answers "phi4-mini:latest" even when asked for "phi4-mini"
    ollama(
        **{
            "/api/ps": FakeResponse(
                {"models": [{"model": "phi4-mini:latest", "size_vram": 3 * 1024 * 1024}]}
            )
        }
    )
    engine = brain_engines.build(BrainConfig(engine="ollama", model="phi4-mini"))

    assert engine.vram_mb() == 3


def test_vram_of_a_model_that_is_not_loaded_is_zero(ollama: Any) -> None:
    ollama(**{"/api/ps": FakeResponse({"models": [{"name": "otro", "size_vram": 999}]})})
    engine = brain_engines.build(BrainConfig(engine="ollama", model="llama3.1:8b"))

    assert engine.vram_mb() == 0


def test_vram_that_cannot_be_read_is_zero_not_a_crash(ollama: Any) -> None:
    # Informative, not critical: a sweep must not stop because /api/ps hiccuped
    ollama(**{"/api/ps": OSError("connection refused")})
    assert brain_engines.build(BrainConfig(engine="ollama")).vram_mb() == 0


def test_unloading_takes_the_model_off_the_card(ollama: Any) -> None:
    client = ollama()
    brain_engines.build(BrainConfig(engine="ollama", model="qwen3:8b")).unload()

    assert client.posts[0][1] == {"model": "qwen3:8b", "keep_alive": 0}


def test_unloading_a_model_that_will_not_answer_is_not_an_error(ollama: Any) -> None:
    # It runs between measurements; a failure there must not stop the sweep
    ollama(post=OSError("connection refused"))
    assert brain_engines.build(BrainConfig(engine="ollama")).unload() is None


def test_a_stream_that_ends_without_a_done_marker_still_finishes(ollama: Any) -> None:
    # A dropped connection ends the iteration rather than the loop's break. What
    # arrived is what the caller gets; it must not hang or raise
    ollama(stream=FakeResponse(lines=[_line("uno"), _line(" dos")]))
    engine = brain_engines.build(BrainConfig(engine="ollama"))

    assert list(engine.stream([brain_engines.Message(role="user", content="hola")])) == [
        "uno",
        " dos",
    ]


def test_httpx_missing_reports_a_broken_install(missing: Any) -> None:
    # It is a core dependency, like faster-whisper: absent means the install is wrong
    missing("httpx")
    with pytest.raises(RuntimeError, match="pip install httpx"):
        brain_engines.build(BrainConfig(engine="ollama")).load()
