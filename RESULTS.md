# Transcription benchmark

Measured on 2026-07-31 over 20 Rioplatense Spanish phrases with their real
transcripts ([OpenSLR SLR61](https://www.openslr.org/61/)), 95 seconds of audio,
on a 16 GB RTX A5000. Reproducible with `make bench`.

| Model | Where | Precision | WER | Realtime factor | Load | VRAM |
|---|---|---|---|---|---|---|
| `large-v3-turbo` | cuda | int8_float16 | **2.0%** | 19.1x | 2.0s | 1056 MB |
| `large-v3-turbo` | cuda | float16 | **2.0%** | 18.8x | 1.5s | 2080 MB |
| `medium` | cuda | float16 | **2.4%** | 18.0x | 1.3s | 1919 MB |
| `medium` | cuda | int8_float16 | **2.4%** | 18.0x | 1.7s | 894 MB |
| `large-v3` | cuda | float16 | **2.7%** | 12.2x | 2.3s | 3776 MB |
| `small` | cuda | float16 | **5.5%** | 29.2x | 0.5s | 640 MB |
| `small` | cpu | int8 | **5.5%** | 3.8x | 0.8s | — |
| `small` | cuda | int8_float16 | **6.2%** | 27.6x | 0.8s | 288 MB |
| `base` | cuda | float16 | **13.4%** | 34.5x | 0.3s | 224 MB |
| `base` | cpu | int8 | **13.4%** | 9.2x | 0.5s | — |
| `tiny` | cuda | float16 | **19.0%** | 33.5x | 3.1s | 298 MB |
| `tiny` | cpu | int8 | **19.3%** | 14.8x | 0.4s | — |

## What was chosen

**`large-v3-turbo` on GPU with int8_float16**: 2.0% error at 19x realtime and 1 GB
of VRAM. It is in `config/transcriber.toml`.

It is not what the rule dictated. The rule — drop anything above 10% WER and, of
what is left, take the fastest — picked `small`, and that pick was knowingly
overridden, for the reasons below.

## Why the rule was not enough

When you choose "the fastest of the ones accurate enough", the speed criterion
stops discriminating as soon as everything has speed to spare. For a
three-second phrase:

| | WER | Processing time |
|---|---|---|
| `small` | 5.5% | 0.10 s |
| `large-v3-turbo` | 2.0% | 0.16 s |

Six hundredths of a second apart, imperceptible in a conversation. In exchange,
`large-v3-turbo` makes **less than half the errors**. With `int8_float16` it also
takes 1 GB of VRAM instead of 2, and still runs at 19x.

When everything has speed to spare, "the fastest" stops discriminating and only
pays in accuracy. With a 3% ceiling instead of 10% (`make winner MAX_WER=0.03`)
the rule reaches the same conclusion on its own.

## Other things the table shows

**The small models are not worth it.** `tiny` and `base` sit around 19% and 13%
error: one word in six wrong. In a conversation that is useless, and they only
win a few milliseconds.

**int8 costs almost no quality and saves memory.** `large-v3-turbo` gives the same
2.0% in float16 as in int8_float16, with half the VRAM. Once the GPU is shared
with the model that reasons, that half matters.

**`large-v3` does not beat `large-v3-turbo`.** It is slower, takes nearly twice the
memory and transcribes slightly worse (2.7% against 2.0%). Turbo dominates it in
all three columns.

**CPU is viable for the small ones.** `small` on CPU gives the same 5.5% error at
3.8x realtime: usable with no GPU, though a three-second phrase goes from 0.1 s to
0.8 s.

---

# Voice benchmark

Measured on 2026-07-31. **Every** voice published in the three nearby-accent
locales — es-AR, es-UY and es-ES — with the two engines that have them. Nothing
cloned. Eight phrases: five with technical vocabulary and three questions.
Synthesised and transcribed back with module 2 (`large-v3-turbo`) to measure
intelligibility. Reproducible with `make bench-voice`.

| Engine | Voice | Round-trip WER | English | Loses | First audio | Realtime factor |
|---|---|---|---|---|---|---|
| `edge` | es-ES-AlvaroNeural | **0.0%** | **12/12** | — | 0.29s | 9.1x |
| `edge` | es-ES-ElviraNeural | **0.0%** | **12/12** | — | 0.29s | 9.5x |
| `edge` | es-ES-XimenaNeural | **1.2%** | 11/12 | deploy | 0.30s | 9.3x |
| `edge` | es-AR-TomasNeural | **1.4%** | 11/12 | tests | 0.31s | 9.1x |
| `edge` | es-UY-MateoNeural | **1.4%** | 11/12 | tests | 0.29s | 8.7x |
| `edge` | es-AR-ElenaNeural | **2.5%** | 11/12 | tests | 0.31s | 8.6x |
| `piper` | es_ES-sharvard-medium | **3.9%** | 10/12 | bucket, mergear | 0.10s | 28.1x |
| `edge` | es-UY-ValentinaNeural | **6.2%** | 9/12 | BigQuery, bucket, tests | 0.31s | 8.8x |
| `piper` | es_ES-carlfm-x_low | **6.6%** | 10/12 | Python, tests | 0.05s | 53.0x |
| `piper` | es_ES-davefx-medium | **7.7%** | 10/12 | bucket, tests | 0.09s | 29.1x |
| `piper` | es_ES-sharvard-medium#1 | **10.1%** | 8/12 | bucket, logs, mergear, tests | 0.09s | 31.2x |
| `piper` | es_AR-daniela-high | **10.4%** | 9/12 | bucket, pull request, ticket | 0.39s | 6.3x |
| `piper` | es_ES-mls_9972-low | **77.0%** | 6/12 | six of the twelve | 0.14s | 44.9x |

On edge-tts these are the seven that exist in those three locales, not one more.
On Piper, the Rioplatense Daniela — trained, not cloned — plus the four published
Castilian ones: that is everything available without training a voice yourself.

Piper's numbers move by up to three points between runs, because its synthesis
carries random noise inside. edge's are stable. The order between engines does not
change, but Piper's decimals should not be read as exact.

## The ones that pronounce English properly

This is the column that decides, because a conversation about programming is full
of loanwords. With the transcriber configured as it ships, six voices recover 11 or
12 of the 12 terms: the two Castilian ones at the top get all of them, and Ximena,
Tomás, Mateo and Elena all but one.

Below that the fall begins. **Valentina** loses three, and the Piper voices between
two and six: not one of the five saves *bucket*.

## Careful with this number: the transcriber goes in with a cheat sheet

There is a trap in the table above and it is worth keeping in mind, because it
changes what the numbers mean.

`config/transcriber.toml` carries an `initial_prompt` with the domain vocabulary
— *Python, bucket, BigQuery, backlog, pull request, deploy…* — which is precisely
the list of terms the English column measures. In other words, the transcriber is
being told in advance which words to expect.

You can see it by measuring the same thing with the transcriber unprimed:

| Voice | Without the cheat sheet | With it |
|---|---|---|
| edge · es-AR-TomasNeural | 1.4% · 11/12 | 1.4% · 11/12 |
| edge · es-AR-ElenaNeural | 10.0% · 7/12 | 2.5% · 11/12 |
| piper · es_ES-sharvard-medium | 11.4% · 7/12 | 3.9% · 10/12 |

For Tomás nothing changes: it pronounces well and needs no help. For Elena and
sharvard everything changes, because the prompt rescues the words they say badly.
**The primed number measures the whole pipeline; the unprimed number measures the
voice.** And a person's ear carries no `initial_prompt`: if the voice says
*Baki TV Keri*, that is what the listener hears, however well Whisper recovers it.

Both numbers are true and answer different questions. For choosing a voice, the
unprimed one rules.

## What was chosen

**edge-tts with `es-AR-TomasNeural`**, in `config/voice.toml`. It is the only one
that comes first in both measurements: 1.4% WER and 11 of 12 terms with the cheat
sheet and without it. It does not need anyone to correct its pronunciation.

**About the tie-break rule.** The rule said to drop anything above 5% WER and, of
what is left, take the quickest to start sounding. Applied to the letter over the
primed table it would pick **`piper · es_ES-sharvard-medium`**, which starts
sounding in 0.10 s against edge's 0.31 s and is local on top of that. It is not
chosen, for two reasons, both demonstrated above:

1. It only gets under 5% thanks to the `initial_prompt`. Without it, it scores
   11.4% and loses five terms out of twelve. The speed is real; the
   intelligibility is not.
2. It is a male Castilian voice. No metric measures accent, but the accent is the
   reason Rioplatense voices were being looked for in the first place.

If cutting the network out ever matters more than the accent, sharvard is the
candidate and it is two lines in the TOML. Among the edge voices the speed
tie-break distinguishes nothing: all seven start sounding between 0.29 and 0.31 s,
which is network time rather than a property of the voice.

## The round-trip WER, and what it does not measure

The quality of a voice has no objective metric, but its intelligibility does: a
known phrase is synthesised, transcribed with module 2 and compared. If the
transcriber cannot understand it, a person is not going to understand it well
either.

What it does **not** measure is whether it sounds natural, or whether it lifts the
intonation on a question. A voice can read a question dead flat and still score
0%. That is why the benchmark keeps two samples of every voice — a phrase full of
loanwords and a question — and the voice page puts them side by side to be judged
by ear.

## Piper: blazing fast, and harder to understand

Piper was the bet: local, 60 MB, no network. It starts sounding three to six times
sooner than edge — 0.05 to 0.10 s — and that is a real advantage.

What it cannot do is pronounce English. Not one of its five voices recovers
*bucket*, and without the transcriber's cheat sheet none gets under 8%. The
pattern is always the same:

| Said | Understood |
|---|---|
| El **pull request** de ayer ya está **mergeado** | El **purre que esté** ayer ya está **enverdeado** |
| una lista por **comprensión** | una lista por **compensión** |

They are voices trained on Spanish only, and they pronounce English words as if
they were Spanish. For talking about tickets and sprints that grates, which is
exactly what is going to be talked about here.

**Daniela**, the trained Rioplatense voice from the previous system, is among the
worst of the group: 10.4% primed and 15.1% unprimed. It is the only Piper voice
with the right accent and it fails for the same reason as the rest.

`es_ES-mls_9972-low` is simply unusable: 77%. It is trained on public-domain
audiobooks with little material, and it shows.

## If the network ever has to be cut out

edge-tts synthesises on Microsoft's servers: today it is the only part of the loop
that goes out to the internet. The local replacement exists — XTTS cloning a
reference gave a WER inside the ceiling in earlier sweeps — but it costs close to
1 s to the first audio and 1.8 GB of VRAM that the reasoning model is going to
need. It is three lines in the configuration file.

---

# Reasoning benchmark

Measured on 2026-07-31 on a 16 GB RTX A5000 Laptop, with Ollama.
**Seventeen models**, sixteen turns each. Reproducible with `make bench-brain`.

The input is not clean text: the sixteen phrases were spoken with module 3 and
transcribed with module 2, and what reaches the model is whatever came out of
that. It is what it will really receive.

| Model | First sentence | Worst case | Discipline | Speakable WER | Tokens/s | VRAM |
|---|---|---|---|---|---|---|
| `llama3.1:8b` ✅ | **0.75s** | 0.96s | **94%** | **0.4%** | 37 | 5027 MB |
| `phi4-mini` | **0.44s** | 0.67s | 88% ✗ | 1.1% | **68** | 2944 MB |
| `qwen2.5:7b-instruct` | **0.57s** | 0.83s | 94% | 5.5% ✗ | 36 | 4528 MB |
| `gemma3:4b` | **0.75s** | 1.04s | 88% ✗ | 0.3% | 38 | **2742 MB** |
| `aya-expanse:8b` | **0.75s** | 1.05s | 88% ✗ | 0.3% | 37 | 5436 MB |
| `gemma3:12b` | 1.09s ✗ | 1.51s | 69% ✗ | 0.6% | 21 | 7672 MB |
| `qwen3.5:0.8b` | 2.35s ✗ | 10.88s | 0% ✗ | — | 0 | 1057 MB |
| `qwen3.5:2b` | 3.59s ✗ | 3.78s | 0% ✗ | — | 0 | 2308 MB |
| `gemma4:e2b-it-qat` | 3.63s ✗ | 14.13s | 38% ✗ | 2.7% | 3 | 1573 MB |
| `qwen3:4b` | 4.41s ✗ | 5.04s | 0% ✗ | — | 0 | 3030 MB |
| `qwen3:8b` | 4.51s ✗ | 7.11s | 88% ✗ | 1.1% | 9 | 5319 MB |
| `jobautomation/OpenEuroLLM-Spanish` | 5.05s ✗ | 6.57s | 75% ✗ | 0.6% | 4 | 918 MB |
| `qwen3.5:4b` | 5.30s ✗ | 5.56s | 0% ✗ | — | 0 | 3054 MB |
| `gemma4:e4b-it-qat` | 5.81s ✗ | 6.43s | 25% ✗ | 2.5% | 2 | 2943 MB |
| `qwen3:14b` | 6.27s ✗ | 10.67s | 81% ✗ | 2.0% | 6 | 9199 MB |
| `qwen3.5:9b` | 8.11s ✗ | 8.73s | 0% ✗ | — | 0 | 5379 MB |
| `gemma4:12b-it-qat` | 10.90s ✗ | 12.31s | 12% ✗ | — | 0 | 7303 MB |

Left out of the sweep for size, not for quality: **qwen3.6** starts at 27B (17 GB),
**qwen3-next** weighs 50 GB, **gemma4:31b** 20 GB and **mistral-small3.2** publishes
nothing below 13 GB. None of them fits in 16 GB with the transcriber alongside.

## What each column measures

**First sentence**: when speaking can start. Not the first token — module 3 needs a
whole sentence to synthesise, so a model that dribbles out loose words for two
seconds has not started answering. The median, so one slow turn does not colour
the number, with the worst case alongside.

**Format discipline**: what share of replies can be pronounced as they are. It
fails on markdown, bullets, code blocks, emojis, drifting into English or going
past three sentences. A correct reply with bullets is useless read out loud.

**Speakable WER**: the reply synthesised with module 3 and transcribed back with
module 2. It catches the model that answers with variable names or URLs, which read
terribly even when the content is fine.

## What was chosen

**`llama3.1:8b`**, in `config/brain.toml`. 0.75 s to the first sentence, 94%
discipline and 0.4% speakability WER. **The only one of the seventeen that passes
all three filters.**

And there is a stronger reason than that, which came out of running the sweep four
times: **it is the only one that passed all three filters on all four passes.** The
other candidates came and went. It is worth looking at, because it explains why the
winner of a single run should not be trusted:

| Model | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
|---|---|---|---|---|
| `llama3.1:8b` | ✅ 100% / 0.8% | ✅ 100% / 0.0% | ✅ 100% / 1.0% | ✅ 94% / 0.4% |
| `qwen2.5:7b` | ✗ 88% | ✅ 100% / 3.3% | ✅ 94% / 4.1% | ✗ 5.5% WER |
| `gemma3:4b` | ✅ 100% / 1.1% | ✗ 88% | ✅ 94% / 0.8% | ✗ 88% |

All three are grazing the thresholds, and the generator is random: at
`temperature 0.6` the same question gives different answers, and one reply longer
than three sentences moves discipline six points at a stroke. **The rule cuts
exactly where the noise is.** With that table in front of you, "the one that always
passes" is a better criterion than "the one that passed today".

The two worth revisiting if anything changes: **`phi4-mini`** is nearly twice as
fast (0.44 s, 68 tokens per second) and takes 2.9 GB, but overruns too often; and
**`gemma3:4b`** takes half the VRAM with an excellent WER, and fails for the same
reason.

## The models that reason are no use for talking

This is the clearest finding of the sweep, and it is not one model's fault: it is
**eight of the seventeen**, the qwen3 and qwen3.5 families and the `qat` variants of
gemma4. They think before answering and that costs between 2 and 11 seconds to the
first sentence. Against llama's 0.75 s there is no comparison to be made in a
conversation.

Worse still: **five of them return an empty reply.** The four `qwen3.5` models and
`qwen3:4b` spend the entire token budget reasoning and never get to say anything.
Zero out of sixteen. It is not that they answer badly.

And it cannot be switched off through the API. `"think": false` in Ollama 0.32 does
not disable reasoning: what it does is stop keeping it apart, so the model's inner
monologue lands inside the reply — in English, at that — and would come out of the
speaker. Omitting the field at least routes it to `message.thinking` and leaves the
reply clean; the delay is still there.

## The Spanish-specialised ones did not win

Two entered the sweep for being multilingual: **`aya-expanse:8b`**, trained for it,
and **`jobautomation/OpenEuroLLM-Spanish`**, trained for Spanish outright. Neither
adds anything here.

Aya ties with gemma3:4b on everything (0.75 s, 88%, 0.3%) and takes twice the
VRAM. OpenEuroLLM-Spanish takes 5.05 s to the first sentence and gives 4 tokens per
second, which rules it out on its own. It makes sense: this module's problem is not
knowing Spanish — they all do — but answering short, fast and without markdown.

## What was dropped on format

`phi4-mini` is the fastest of all and falls on discipline. `gemma3:12b` drops to
69%: the big model of the family obeys the format **worse** than the small one,
which manages 88% while being three times lighter.

Worth saying that **discipline is a ratio over sixteen turns**, so each badly shaped
reply is worth six points. It started out measured over eight, where it was worth
twelve, and there the same model moved from 88% to 100% between two consecutive
passes. With sixteen the noise drops, but the difference between 88% and 94% is
still a single reply.

## A bug that invalidated earlier measurements

While building this it turned out that **`config/` was neither copied into the image
nor mounted in the container**. Every `.load("config/...")` inside fell silently back
to the defaults: the file did not exist and the config returned defaults without
complaining.

The transcriber has the same default model as the TOML, so it went unnoticed, but it
ran with no `initial_prompt` and in `float16` instead of `int8_float16`. The first
voice table was measured that way, without the vocabulary cheat sheet. That is what
explains the difference between the two columns in the section above.

Fixed by mounting `./config:/app/config:ro` in the compose file. Mounted and not
copied: editing a TOML has to take effect without rebuilding the image.
