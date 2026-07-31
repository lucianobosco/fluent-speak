# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`fluent-speak` — a voice-driven programming assistant, Python 3.11+, built as **four independent modules** rather than as layers. See `PLAN.md` for the design and `RESULTS.md` for the measurements behind every model choice.

An earlier version of this repo was a hexagonal / ports-and-adapters application (`domain/`, `application/`, `infrastructure/`, `adapters/`, `kernel/`, `shared/`). **That tree was removed.** If you find those directories on disk they are empty leftovers with stale `__pycache__`; git has none of them. Do not restore that structure or write code against it.

### Language convention

Code, identifiers, comments and docstrings are in **English**. Everything the user reads — Streamlit labels, CLI output, log lines, help strings — stays in **Spanish** (rioplatense). Keep both halves of that rule.

A few Spanish identifiers survived the translation and are load-bearing because they cross process boundaries as Redis keys or job fields: `frase_final`, `persona_a` / `persona_b`, `voz_a` / `voz_b`, `turnos_dados`, `Channel._cliente`, the `desde=` keyword in `Channel.turns()`. Renaming any of them means renaming it in the UI, the CLI worker and whatever is already sitting in Redis, all at once. Leave them unless you are doing exactly that.

## Commands

```bash
make                       # self-documenting target list
make up                    # everything + the UI on http://localhost:8501
make down / logs / shell

make data                  # OpenSLR SLR61 samples with transcripts (~530 MB)
make bench                 # module 2, every transcriber combination
make bench-voice           # module 3, every voice engine
make modelos && make bench-brain   # module 4, pulls the Ollama models first
make save                  # version the last benchmark into benchmarks/
make winner                # apply the decision rule to what is already measured

make simulate APERTURA="..." TURNOS=10    # two agents talking, from the terminal
make test / lint / fmt     # inside the container

pytest tests/ -q                          # or on the host, needs a .venv
pytest tests/test_channel.py -q           # a single file
ruff check src/ tests/ && ruff format src/ tests/
```

`tests/` is **not** mounted into the container, so `docker compose exec app pytest tests/...` fails. Use `make test`, which mounts it, or a host `.venv` (`pip install -e ".[dev]"`).

## Architecture

Four modules. None of them knows the others exist; each has its own config, its own diagnostics and its own tests.

```
transcriber/   module 2 — audio in, text out, no state, no hardware
voice/         module 3 — text in, audio out
brain/         module 4 — text in, text out, with memory
                        (module 1, the recorder, is not built yet)

benchmark/     measures the three built modules and picks a winner by rule
simulator.py   two brains talking to each other THROUGH modules 2 and 3
channel.py     Redis: the UI requests, the simulator runs, turns stream back
cli.py         typer entry point (bench, bench-voice, bench-brain,
               simulate, simulate-serve, winner, ui)
ui/            Streamlit: portada + one page per module + the simulator
config/        transcriber.toml, voice.toml, brain.toml
```

Every module has the same shape, and a new one should copy it:

- `Engine(Protocol)` — the third-party thing behind a protocol, so tests run with a double.
- `build(config)` — the only place a concrete engine class is named.
- `XxxConfig` with `from_dict` / `load(path)`, unknown keys logged and ignored, env vars winning over the file.
- `Xxx` — the module itself, taking `engine` by constructor injection.
- `diagnostics.py` — counters and the last N attempts, bounded, in memory.

Third-party imports happen **inside** methods or a lazy `_get_*()`, never at module scope. The whole suite runs with no torch, no GPU, no models and no network, and that is what keeps it fast; an adapter that imports its SDK at import time breaks it for everyone.

### The simulator

`simulate()` alternates two `Brain`s. What travels between them is **what the other one understood** (`turn.understood`), not what was said: the reply is synthesised by module 3 and transcribed back by module 2, so transcription error accumulates along the conversation. That line — `heard = turn.understood` — is the whole point of the exercise. Do not "fix" it to pass `said`.

The UI never runs a conversation. It pushes a job onto Redis (`Channel.request`) and the `simulate-serve` worker in the `simulador` container picks it up with a blocking `blpop`. Turns are published one by one as they happen, so the page can show them live.

### Redis contract — the parts that bite

These four were all real bugs. They look like details and they are not:

- **`rescue_stale()` is called by the page on every rerun**, not only by the simulator on startup. A conversation that was just requested is `queued` and has **no heartbeat yet** — nobody has picked it up. Without `QUEUE_GRACE_S` the page killed the conversation the user had just started, half a second before the simulator got to it, and then froze on that false `finished`. That grace period is the fix; keep it.
- **`Channel.deleted(ident)`** exists because `publish()` and `finish()` refusing to write is not the same as stopping. Deleting a conversation while it ran left the loop thinking and speaking into the void, holding the GPU and leaving the next job queued behind it. `simulate()` checks it once per turn.
- **`start()` merges into the stored state, it does not replace it.** The worker only knows four fields; writing just those erased the nudge, the closing phrase and both profiles, so there was no way to tell what a conversation had been launched with.
- **The heartbeat has a TTL.** `busy()` ignores a `running` conversation with no heartbeat, which is what stops a dead simulator from blocking every future conversation forever.

### Streamlit notes

- `@st.cache_resource` must cache **only the Redis connection**, never the `Channel` object. Caching the instance means the page keeps an object of the old class after any edit to `channel.py`, and you get `AttributeError` on a method you just wrote.
- A fragment cannot re-evaluate its own `run_every`. When the state changes, the page needs a full `st.rerun(scope="app")` — the fragment repaints the thread, but the buttons, the list marks and the form are drawn by the main script.
- Autoplay only works from a user gesture **in the same document**; a component iframe does not inherit it. That is why the chained player is `st.audio(autoplay=True)` in the main document and not a custom component.

### Docker

`./src` and `./config` are mounted, so edits take effect without rebuilding. **But Python caches modules**: after touching anything under `src/`, `docker compose restart app simulador`. Half a day was lost to containers running pre-translation code.

`config/` in particular has to stay mounted. Without it every `Config.load("config/…")` silently falls back to defaults — the transcriber ran a whole benchmark with no `initial_prompt` and nobody noticed until the numbers looked wrong.

`app` and `simulador` share the image; `ollama` and `redis` are separate services. Models live in named volumes, never baked in.

### Benchmarks

- **Do not prime the transcriber with the phrases being measured.** Passing the test vocabulary as `initial_prompt` inflates every voice and compresses the differences between them. `RESULTS.md` reports both the primed and unprimed numbers for exactly this reason.
- Module 4's latency metric is **time to first complete sentence**, not first token: module 3 cannot start speaking until there is a full stop.
- VRAM has to be read from `/api/ps` **filtered by model name** (normalising `:latest`), with models unloaded between measurements. Summing everything loaded attributes the whole GPU to whichever model is being measured.
- Ollama's `"think": false` does **not** disable reasoning — it stops separating it, and the monologue lands in the reply. Omitting the field routes it to `message.thinking` instead.
- piper ignores `speed` unless it is passed as `SynthesisConfig(length_scale=1/speed)`.

## CI

`.github/workflows/ci.yml` runs ruff, `ruff format --check` and the suite on 3.11 and 3.12, then builds the image and boots it. One step asserts torch is **absent** from the test environment; that guard is what keeps the lazy-import rule from rotting. Don't add heavy extras to the CI install to make something pass.

## Known state

- **Module 1, the recorder, does not exist.** Everything downstream is fed from files or from the simulator.
- **The chosen models**: `large-v3-turbo` (module 2), `edge` + `es-AR-TomasNeural` (module 3), `llama3.1:8b` (module 4). Each won on measurements recorded in `RESULTS.md` and `benchmarks/`.
- **The simulator's profiles do not do their job yet.** *El que quiere cerrar* closes subtopics instead of forcing the decision, and with a single idea on the table "descarten sin piedad" pushes the other one to invent proposals to reject. Both observed across two runs.
- **Transcripts are written when the conversation ends, not as it goes.** A finished conversation only lives in Redis under a 24 h TTL, so anything not archived before then is gone.
- **Proper nouns are module 2's blind spot**: "Stripe" became "Constraip", "Contraip" and "Contraib" across four turns, and both agents carried on discussing the invented provider. WER stays low because it is one word among many — which is exactly why WER alone does not tell you the conversation broke.
