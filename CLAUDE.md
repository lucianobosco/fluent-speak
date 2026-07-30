# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`fluent-speak` — voice-driven programming assistant (STT → LLM → TTS) in Python 3.11+, built as a hexagonal / ports-and-adapters application. Docstrings, comments and user-facing strings are in Spanish; keep that convention.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                                    # no .venv is committed; create one first

pytest tests/ -v                                    # asyncio_mode = "auto" (no @pytest.mark.asyncio needed)
pytest tests/unit/test_settings.py::test_legacy_silence_level_maps_to_sensitivity -v   # single test

ruff check src/ tests/                              # line-length 100, target py311
ruff format src/ tests/

fluent-speak ui                                     # console entry point (also: config, devices, models)
streamlit run src/fluent_speak/adapters/streamlit_components/app.py
```

`ruff` is not a project dependency — install it separately. The unit + integration suites run without torch, pyaudio, webrtcvad or network access, because every adapter imports its heavy dependency lazily. Keep it that way: a new adapter that imports its SDK at module scope breaks the suite on machines that don't have it.

## Architecture

Dependencies point inward. `domain/` imports nothing from outer layers; `infrastructure/` implements domain ports; `application/` wires and orchestrates; `adapters/` are the entry points.

```
domain/model      Message, Conversation, ConversationStatus, VoiceSettings
domain/port       Protocols: LLMProvider, SpeechToTextProvider,
                  TextToSpeechProvider, VoiceActivityDetector
domain/service    ConversationService (history, truncation) — no adapter knowledge
infrastructure/   llm/{openai,ollama,groq}, stt/faster_whisper, tts/{edge_tts,coqui}, vad/webrtc
application/      providers.py = composition root (build_llm/stt/tts/vad + Providers bundle)
                  voice_turn.py = the STT→LLM→TTS use case
kernel/           settings.py — loads config/settings.toml into dataclasses
adapters/         cli/commands.py (typer), streamlit_components/ (app.py + volume_meter.py)
shared/           audio_utils.py (PCM→WAV, chunking), logger_config.py (loguru)
```

The turn logic lives in `application/voice_turn.py`, **not** in the Streamlit app — that is what makes it testable with port doubles (`tests/integration/test_voice_turn.py`). A new UI should call `run_voice_turn`, not reimplement the chain.

Concrete adapter classes are only named inside `application/providers.py`. Everything else talks to the ports.

### Port contracts

- `LLMProvider.generate(messages: Sequence[Message], model=None, temperature=0.1, max_tokens=8192) -> str`, plus `generate_stream(...) -> AsyncIterator[str]` and `list_available_models() -> list[str]` (returns `[]` instead of raising when the backend is unreachable).
- `SpeechToTextProvider.transcribe(audio_data, sample_rate=16000, language=None, **kwargs) -> Transcript` (`text`, `timings`, `language`).
- `TextToSpeechProvider.synthesize(text, voice=None, speed=1.0, **kwargs) -> SynthesisResult` (`audio_data`, `format`, `sample_rate`, `duration`). The method is `synthesize`, not `speak`. Check `format` before playing — edge-tts returns `mp3`, Coqui returns `wav`.
- `VoiceActivityDetector.listen(on_speech_start, on_speech_end, silence_threshold_seconds=1.5)`. `WebRTCVAD.listen` also accepts `on_audio_chunk`, runs the capture loop in a worker thread (`asyncio.to_thread`) and only returns once `stop()` is called from elsewhere. **Its callbacks fire on that worker thread.**

### Adapter conventions

Every adapter follows the same shape — copy it when adding one:

- A plain (non-dataclass) `XxxConfig` class with keyword defaults, and `XxxAdapter(Port)` taking `config: XxxConfig | None = None`.
- A `NAME` class constant (`"ollama"`, `"faster-whisper"`, `"edge-tts"`, …).
- Third-party imports happen **inside** methods or a lazy `_get_model()` / `_get_client()`, re-raising `ImportError` as a `RuntimeError` with the pip install hint.
- Blocking work goes through `loop.run_in_executor(...)` / `asyncio.to_thread(...)`; async SDK clients (`AsyncOpenAI`) are awaited directly, never wrapped in an executor.
- Module-level private helpers (`_build_ollama_prompt`, `_message_to_openai`, `_prepare_audio`) live at the bottom of the file and are unit-tested directly in `tests/unit/test_adapters.py`.

Adding a provider: new file under the matching `infrastructure/` subpackage implementing the port, then a branch in the matching `build_*` factory in `application/providers.py`, then the key in `config/settings.toml`.

### Configuration

`kernel/settings.py` reads `config/settings.toml` into `Settings` dataclasses; a missing file falls back to defaults, unknown keys are logged and ignored, and an empty `llm.api_key` is filled from `OPENAI_API_KEY` / `GROQ_API_KEY` depending on the provider. `vad.silence_level` is accepted as a legacy alias of `vad.sensitivity`.

### Domain notes

- `domain/model/message.py` is a deprecated re-export shim; import `Message` from `domain.model.conversation`.
- Audio format across the pipeline: raw PCM, 16 kHz, mono, 16-bit signed LE. `_prepare_audio` in the STT adapter also accepts already-encoded WAV/Ogg/FLAC/MP3, which is what the browser recorder hands over.
- WebRTC VAD only accepts 10/20/30 ms frames, and `pyaudio.Stream.read()` counts **frames, not bytes** — `_frames_per_chunk` vs `_bytes_per_chunk` in `webrtc_vad.py` exists for exactly that reason.

### Still pending

Standalone microphone capture driven by a global hotkey (F9 / Ctrl+Space per `IMPLEMENTATION_PLAN.md`) is not implemented: the Streamlit UI records through the browser's `st.audio_input`, and `WebRTCVAD` is wired but no entry point drives it end to end. `pynput` is declared as a dependency for that future work.
