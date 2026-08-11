# Plan

Four independent modules, each with its own configuration, its own diagnostics and
its own tests. They come together through a reasoning model; until then none of
them knows the others exist.

```
┌─ MODULE 1: recorder ────────────┐     ┌─ MODULE 2: transcriber ─┐
│  opens the microphone           │     │                         │
│  detects when you speak         │ ──> │  audio  ──>  text       │
│  cuts when you stop             │     │                         │
│  drops anything not your voice  │     │  no state               │
└─────────────────────────────────┘     └─────────────────────────┘
        hands over phrases of audio               no hardware

                                        ┌─ MODULE 4: brain ───────┐
                                        │  text  ──>  text        │
                                        │  with a memory of its own│
                                        └───────────┬─────────────┘
                                                    v
                                        ┌─ MODULE 3: voice ───────┐
                                        │  text  ──>  audio       │
                                        └─────────────────────────┘
```

## Why this way

Module 2 touches no hardware and keeps no state, so it can be tested from files:
throw a hundred WAVs at it and compare texts. That is what makes it possible to
get it right before going on.

The only platform-specific thing is opening the microphone, and it lives inside
module 1. PortAudio already covers Linux, macOS and Windows through the same API;
native implementations are only needed if that dependency or its latency ever
becomes a problem.

Cutting on silence is not platform-specific: it is the same code over PCM buffers
on all three. It goes in module 1 because deciding where a phrase begins and ends
is part of recording, not of transcribing.

Speaker verification also goes in module 1: it decides *which* audio deserves to
get through, not how it is transcribed.

## State

- [x] Previous architecture discarded (6092 lines)
- [x] **Module 2 — transcriber**
  - [x] Audio normalisation (formats, mono, 16 kHz, level)
  - [x] Its own configuration
  - [x] Result models
  - [x] faster-whisper engine, behind a protocol so it can be doubled
  - [x] Diagnostics: timings, counters, last attempts
  - [x] Tests with no hardware and no network
  - [x] WER benchmark over real speech, in Streamlit and inside Docker
  - [x] Default configuration chosen by measuring (see RESULTS.md)
- [ ] **Module 1 — recorder**
  - [ ] Audio source (PortAudio) and a file source for tests
  - [ ] Cutting on silence
  - [ ] Speaker verification and enrolment
  - [ ] Diagnostics: level, dropped phrases and why
- [x] **Module 3 — voice**
  - [x] Three engines behind the same protocol: Piper, edge-tts and XTTS
  - [x] Diagnostics, with the time to first audio kept apart from the total
  - [x] Intelligibility benchmark: synthesise and transcribe back with module 2 to
        measure the WER against the original, over every voice published in es-AR,
        es-UY and es-ES
  - [x] A separate measure of how many English terms survive: that is the column
        that tells voices apart, not the overall WER
  - [x] Two samples per voice in the interface —one with loanwords and one
        question— to judge naturalness and intonation by ear
  - [x] Tests with no network and no GPU
  - [x] Default configuration chosen by measuring (see RESULTS.md)
  - [ ] Playback: lives outside the module, it is the caller's business
- [x] **Module 4 — brain**
  - [x] Its own configuration, with the system prompt inside
  - [x] Ollama engine over HTTP, behind a protocol so it can be doubled
  - [x] Delivery by whole sentences, not by tokens: that is what module 3 needs to
        start speaking before the model has finished
  - [x] Its own history, trimmed oldest-first, with the system prompt outside the
        trim
  - [x] Diagnostics with the median and worst case to the first sentence
  - [x] Tests with no GPU and no network
  - [x] Benchmark with genuinely dirty input —spoken by module 3 and transcribed by
        module 2— measuring wait, format discipline and speakability
  - [x] Default configuration chosen by measuring (see RESULTS.md)
- [x] Simulator of two actors: each with its own voice and brain, talking to each
      other through modules 2 and 3. It needs neither module 1 nor a microphone,
      so it could be built early, and it doubles as the test bench for the whole
      loop
- [ ] Joining module 1 in, to hold a real conversation
- [ ] A network wrapper, if it is needed. HTTP and WebSocket before gRPC: browsers
      do not speak gRPC without a proxy in front, and at localhost scale the
      performance advantage is not noticeable

## Decisions taken

**Transport**: postponed. With a clean Python API, wrapping it in HTTP or gRPC is a
hundred lines. Deciding now would tie our hands for no reason.

**n8n**: not for the voice loop, which needs a round trip in under a second with
streaming audio. But if the modules speak HTTP, n8n consumes them like any other
client. There is nothing to choose today.

## What had to be kept

From the previous version, the details that were expensive to find are what got
rescued — not the code:

- An MP3 with no ID3 tag begins with the MPEG frame sync. Without recognising that
  it is treated as PCM, and Whisper over noise **invents** filler ("Gracias.",
  "Y ya está.") rather than staying quiet
- Hardly any ALSA device opens at 16 kHz mono: you have to open in its native
  format and convert
- Bluetooth headsets do not exist as an ALSA card, only inside PulseAudio
- Defences against hallucination: `vad_filter`, `condition_on_previous_text` false
  and `no_speech_threshold`
- A voice fingerprint depends on the microphone: changing mic forces re-enrolment
- On GPU, `large-v3-turbo` is faster than the small models on CPU *and* more
  accurate. Measured: 0.3 s against 1.3 s for `small` on CPU
- edge-tts's time to first audio is network time, not a property of the voice: the
  same phrase varies more between repetitions than between different voices. It is
  no use as a tie-break within that engine
- The transcriber's `initial_prompt` feeds it the vocabulary, so measuring a voice
  with it enabled measures the whole pipeline and not the voice. A person carries
  no `initial_prompt`
- The reasoning models (qwen3) take between 4 and 7 s to start answering, and
  `"think": false` does not turn it off: it only stops separating the inner
  monologue from the text that is going to be pronounced
- A `.load("config/...")` that cannot find its file returns the defaults without
  saying anything. That is why `config/` is mounted into the container
