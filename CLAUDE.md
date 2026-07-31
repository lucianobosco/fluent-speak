# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`fluent-speak` — voice-driven programming assistant (STT → LLM → TTS) in Python 3.11+, built as a hexagonal / ports-and-adapters application. Docstrings, comments and user-facing strings are in Spanish; keep that convention.

## Commands

```bash
make                                                # self-documenting target list
make setup && make ui                               # the short path; `make ui` installs if needed

python -m venv .venv && source .venv/bin/activate   # or by hand
pip install -e ".[dev]"                             # no .venv is committed; create one first
pip install -e ".[cloud,mic,dev]"                   # extras: cloud, mic, tts-local, dev, all

pytest tests/ -v                                    # asyncio_mode = "auto" (no @pytest.mark.asyncio needed)
pytest tests/unit/test_settings.py::test_legacy_silence_level_maps_to_sensitivity -v   # single test

ruff check src/ tests/                              # rule set pinned in pyproject
ruff format src/ tests/                             # CI runs --check, keep it formatted

fluent-speak ui                                     # also: listen, config, devices, models
streamlit run src/fluent_speak/adapters/streamlit_components/app.py

docker compose up -d                                # app + ollama
docker compose --profile mic run --rm mic           # local microphone (Linux only)
docker build --build-arg EXTRAS=cloud,mic -t fluent-speak .
```

The unit + integration suites run without torch, pyaudio, webrtcvad or network access, because every adapter imports its heavy dependency lazily. Keep it that way: a new adapter that imports its SDK at module scope breaks the suite on machines that don't have it — and inflates the Docker image for everyone who doesn't use that provider.

## Architecture

Dependencies point inward. `domain/` imports nothing from outer layers; `infrastructure/` implements domain ports; `application/` wires and orchestrates; `adapters/` are the entry points.

```
domain/model      Message, Conversation, ConversationStatus, VoiceSettings
domain/port       Protocols: LLMProvider, SpeechToTextProvider,
                  TextToSpeechProvider, VoiceActivityDetector
domain/service    ConversationService (history, truncation) — no adapter knowledge
infrastructure/   llm/{openai,ollama,groq}, stt/faster_whisper, tts/{edge_tts,coqui}, vad/webrtc
                  audio/playback.py — CLI playback, no domain port (a UI detail)
application/      providers.py = composition root (build_llm/stt/tts/vad + Providers bundle)
                  voice_turn.py = the STT→LLM→TTS use case + DEFAULT_SYSTEM_PROMPT
                  listen_session.py = continuous VAD-driven loop over voice_turn
                  mic_session.py = that loop in a background thread, for UIs
                                   that cannot block (the CLI blocks on purpose)
kernel/           settings.py — loads config/settings.toml into dataclasses
adapters/         cli/commands.py (typer), streamlit_components/ (app.py + volume_meter.py)
shared/           audio_utils.py (PCM→WAV, chunking), logger_config.py (loguru)
```

Two entry points, one use case: `fluent-speak listen` drives the WebRTC VAD from the local microphone via `run_listen_session`, the Streamlit app records in the browser. Both end up in `run_voice_turn`. Presentation (printing, playback) is injected as `on_turn`, so the session logic stays testable with doubles — see `tests/integration/test_listen_session.py`, which fakes the VAD's worker thread.

Shared port doubles live in `tests/fakes.py`; don't import fakes from another test module.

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

`kernel/settings.py` reads `config/settings.toml` into `Settings` dataclasses; a missing file falls back to defaults and unknown keys are logged and ignored. Precedence is **env > file > defaults** — `OPENAI_API_KEY`, `GROQ_API_KEY` and `OLLAMA_HOST` override the TOML, which is how the container points at `http://ollama:11434`. The file itself is located via `$FLUENT_SPEAK_SETTINGS`, then `./config/settings.toml`, then a repo-relative path (only correct for editable installs). `vad.silence_level` is accepted as a legacy alias of `vad.sensitivity`.

### Docker

Multi-stage build; `--build-arg EXTRAS` selects the optional-dependency groups, so image size tracks what you actually use (measured: 1.38 GB core, 1.41 GB with `cloud,mic`, 2.9 GB with `tts-local`). Models are **not** baked in — they live in the `models` and `ollama` named volumes. The compose `mic` profile passes `/dev/snd` plus the PulseAudio socket into the container and runs `fluent-speak listen`; that only works on Linux, since Docker Desktop on macOS/Windows has no audio passthrough.

The Makefile's default `EXTRAS` deliberately excludes `mic`: pyaudio compiles against portaudio headers, so a plain `make setup` would fail on a clean machine. `make setup-mic` checks for `portaudio19-dev` and says what to install. Don't "simplify" it back into the default.

### CI

`.github/workflows/ci.yml` runs lint, `ruff format --check`, and the suite on 3.11 and 3.12, then builds the Docker image and boots it. One step asserts torch is **absent** from the test environment — that guard is what keeps the lazy-import rule from silently rotting. Don't add `tts-local` to the CI install to make something pass.

### Domain notes

- `domain/model/message.py` is a deprecated re-export shim; import `Message` from `domain.model.conversation`.
- Audio format across the pipeline: raw PCM, 16 kHz, mono, 16-bit signed LE. `_prepare_audio` in the STT adapter also accepts already-encoded WAV/Ogg/FLAC/MP3, which is what the browser recorder hands over.
- WebRTC VAD only accepts 10/20/30 ms frames, and `pyaudio.Stream.read()` counts **frames, not bytes** — `_frames_per_chunk` vs `_bytes_per_chunk` in `webrtc_vad.py` exists for exactly that reason.

### Still pending

- **Global hotkey** (F9 / Ctrl+Space per `IMPLEMENTATION_PLAN.md`): `fluent-speak listen` opens and closes each turn with the VAD, not with a key. `pynput` sits in the `mic` extra for that work.
- **Echo cancellation**: `listen` ignores input while the assistant is talking (`busy` flag), but on speakers the tail of a response can still bleed into the next turn. Headphones for now. The flip side is covered by `test_speech_while_processing_is_dropped`: speaking over the assistant loses that phrase, by design.
- **Streaming is dead code**: all three LLM adapters implement `generate_stream`, and nothing calls it. The UI and the CLI both wait for the full response before synthesising.
- **The terminal is the primary interface.** `fluent-speak listen` is the point of the project; the Streamlit UI is a monitor and config panel over the same `application/` code. Put shared behaviour in `application/`, never in the Streamlit adapter.
- **The web UI records the *server's* microphone**, via `MicSession`, not the browser's. There is no manual recorder any more. On a remote browser that means it captures the wrong machine — a known limit of the chosen approach, not a bug.
- **Nothing has been run against the real services.** Only edge-tts was exercised for real. Whisper, Ollama, OpenAI, Groq and Coqui are fixed-by-reading, not verified — treat them as suspect when something misbehaves.
- **Third-party gotchas, all load-bearing — don't "simplify" them away:**
  - `mic` uses the `webrtcvad-wheels` fork, not `webrtcvad`: the original imports `pkg_resources`, which setuptools 81+ no longer ships.
  - `tts-local` pins `transformers<5` and installs `coqui-tts[codec]`. coqui-tts declares neither, and without them `from TTS.api import TTS` raises on import (`isin_mps_friendly` gone in 5.x; torchcodec required since torch 2.9).
  - The Dockerfile sets `NUMBA_CACHE_DIR` and `MPLCONFIGDIR` under `/models`. librosa/numba write a cache at import time and default to site-packages, which the unprivileged container user cannot write.
