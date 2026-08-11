# fluent-speak

A voice-driven programming assistant, built as four independent modules and
**chosen by measuring rather than by taste**. Every model in it won a sweep whose
numbers are in [RESULTS.md](RESULTS.md) and whose raw output is versioned under
[`benchmarks/`](benchmarks/).

The headline, on an RTX A5000 with 16 GB:

| Module | What is installed | Measured |
|---|---|---|
| **Transcription** · STT | `large-v3-turbo`, CUDA, int8_float16 | **2.0% WER** · 19.1× realtime · 1056 MB |
| **Speech** · TTS | edge-tts, `es-AR-TomasNeural` | **1.4% round-trip WER** · 11/12 English terms · 0.31 s to first audio |
| **Reasoning** · LLM | `llama3.1:8b` on Ollama | **0.75 s to the first sentence** · 94% format discipline · 0.4% speakable WER |

Twelve transcription combinations, thirteen voices and seventeen reasoning models
were measured to get there. Two of the three winners are **not** what the
decision rule picked, and RESULTS.md argues why in each case — which is the part
worth reading.

Module 1, the recorder, is not built. Everything downstream is fed from files or
from the simulator.

## Getting started

Everything runs in Docker. No Python and no models on the host.

```bash
make              # list what can be done
make data         # download the audio samples with their transcripts (~530 MB)
make bench        # measure the transcription models, one at a time
make bench-voice  # measure the voice engines
make bench-brain  # measure the models that reason (pulls them into Ollama first)
make up           # open the benchmarks at http://localhost:8501
```

A GPU needs the NVIDIA driver and `nvidia-container-toolkit`. Without them, drop
the `deploy.resources` block from `docker-compose.yml` and everything is measured
on CPU.

## How anything gets measured here

The rule is the same in all three modules, and it is the reason the numbers mean
something:

**A metric you cannot check against ground truth is an opinion.** So nothing is
judged by listening or reading. The transcriber is measured against
[OpenSLR SLR61](https://www.openslr.org/61/) — Rioplatense Spanish recorded by
real people, with its exact text. A voice is measured by saying a known sentence
and transcribing it back: if the machine cannot understand it, a person will not
either. A reasoning model is measured on when it can start speaking, whether the
reply can be pronounced at all, and whether it survives the round trip.

**The input is dirty on purpose.** The brain sweep does not hand the models clean
text: every phrase is spoken by module 3 and transcribed by module 2 first, errors
and all, because that is what they will really receive.

**The decision rule is written down, and disobeying it has to be argued.** Drop
whatever fails the ceiling, then take the fastest of what is left; say so plainly
when nobody passes. It picked `small` for transcription and a Castilian Piper
voice for speech, and both were overridden — the interface shows the rule's pick
and the installed one side by side rather than hiding the disagreement behind a
green tick.

## The four modules

None of them knows the others exist. Each has its own config, its own diagnostics
and its own tests.

```
transcriber/   module 2 — audio in, text out, no state, no hardware
voice/         module 3 — text in, audio out
brain/         module 4 — text in, text out, with memory
                        (module 1, the recorder, is not built yet)

benchmark/     measures the three built modules and picks a winner by rule
simulator.py   two brains talking to each other THROUGH modules 2 and 3
channel.py     Redis: the UI requests, the simulator runs, turns stream back
cli.py         the entry point
ui/            Streamlit: an overview, one page per module, and the simulator
config/        transcriber.toml, voice.toml, brain.toml
```

Every module has the same shape: a `Protocol` for the third-party thing, a
`build(config)` that is the only place a concrete class is named, a config that
loads from TOML and ignores unknown keys, and diagnostics that count. Third-party
imports happen **inside** methods, never at module scope — which is what lets the
whole suite run with no torch, no GPU, no models and no network.

### Transcription — audio to text

```python
from fluent_speak.transcriber import Transcriber, TranscriberConfig

ear = Transcriber(TranscriberConfig(model="large-v3-turbo", device="cuda"))
heard = await ear.transcribe(open("phrase.wav", "rb").read())

print(heard.text, heard.elapsed_s, heard.speed_ratio)
```

It takes already-encoded files (WAV, MP3, Ogg, FLAC, WebM) and also raw PCM
wrapped in `RawAudio(pcm, sample_rate, channels)`, because whoever records cannot
always deliver 16 kHz mono: hardly any ALSA device opens that way.

### Speech — text to audio

```python
from fluent_speak.voice import Voice, VoiceConfig

mouth = Voice(VoiceConfig(engine="edge", voice="es-AR-TomasNeural"))
speech = await mouth.say("Hola, ¿cómo va?")

open("out.mp3", "wb").write(speech.audio)
print(speech.first_chunk_s, speech.speed_ratio)
```

It generates; it does not play. `first_chunk_s` is kept apart from the total
deliberately: in a conversation what you notice is how long until you **start**
hearing something, not how long the whole clip takes.

### Reasoning — text to text, with memory

```python
from fluent_speak.brain import Brain, BrainConfig

brain = Brain(BrainConfig(model="llama3.1:8b"))
reply = await brain.think("se me cayó el deploy")
print(reply.text, reply.first_sentence_s)

# or, to start speaking while the model is still writing
async for phrase in brain.think_aloud("contame algo"):
    await mouth.say(phrase)
```

It releases **whole sentences**, not loose tokens, because that is what module 3
needs to start synthesising. Which is why the number that matters is
`first_sentence_s` and not the first token: a model that dribbles words for two
seconds has not yet said anything pronounceable.

It is the only module with state. The history belongs to the instance, which is
what makes two different brains on one engine possible — and that is the
simulator.

## The simulator: two agents talking to each other

Two brains conversing **through modules 2 and 3**. What one says is synthesised
into audio and transcribed back, and what the other receives is the
transcription — not the original text. So the transcriber's error accumulates
along the conversation, and every turn shows *what the other one heard* when it
differs from what was said.

```bash
make simulate OPENING="se me cayó el deploy y no sé por dónde mirar" TURNS=10
docker compose up -d            # or from the browser, at /simulator
```

The page loads no model at all. It puts a job on Redis and the `simulator`
service — the one with the GPU — picks it up and publishes the turns one by one.
It can be stopped halfway, deleted, and another started without restarting
anything.

Three things keep the conversation from collapsing into agreement:

- **Profiles with clashing goals**, not different temperaments. Two temperaments
  converge in twenty turns anyway; two incompatible goals do not.
- **A nudge every N turns**: an invisible note telling the speaker to change
  course. It does not say what to talk about, only to stop going in circles.
- **A closing phrase**: if a turn contains it, the conversation ends there. That
  is what makes an unlimited run safe — they stop when they have decided, not
  when the counter runs out.

Measured over two runs of the same opening, adding the anti-agreement instruction
took turns that begin by agreeing from **58% down to 21%**, and in the second half
of the conversation from **66% to 0%**.

## Working on it

```bash
make check       # everything CI runs: lint, types, tests with coverage
make test        # tests, with the coverage gate
make lint        # style and formatting
make typecheck   # mypy, strict
make leaks       # gitleaks over the tree and the whole history
make fmt         # format
make shell       # a shell inside the container
```

Four gates, and they are the point rather than decoration:

- **395 tests in about a second**, with no models, no GPU and no network. Every
  third-party SDK is reached through a `Protocol` and stood in for by a double,
  and CI asserts torch is **absent** from the test environment so the lazy-import
  rule cannot rot.
- **Coverage of the logic is enforced at 100%**, lines and branches. The Streamlit
  layer is deliberately outside it: it is drawn, not computed, and asserting on
  the HTML streamlit emits would be testing streamlit.
- **mypy strict** over `src`, with the untyped third-party edge stopping at the
  adapters.
- **gitleaks** over the working tree and the whole history, plus a list of names
  that must never be published which lives outside the repository — inside it,
  that list would be the leak.

See [AGENTS.md](AGENTS.md) for the conventions, and the one rule that trips
everyone up first: the code is English, and what is **spoken** is Spanish.
