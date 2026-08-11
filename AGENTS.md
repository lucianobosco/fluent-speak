# Working on this repository

A voice-driven programming assistant built as four independent modules, where every
model was chosen by measuring. `RESULTS.md` holds the numbers and the arguments;
`PLAN.md` holds the design.

An earlier version of this repo was a hexagonal / ports-and-adapters application
(`domain/`, `application/`, `infrastructure/`, `adapters/`, `kernel/`, `shared/`).
**That tree was removed.** If you find those directories on disk they are empty
leftovers with stale `__pycache__`; git has none of them. Do not restore that
structure or write code against it.

## The rule that trips everyone up first

**The code is in English. What is spoken is in Spanish.**

| Is English | Stays Spanish |
| ------------------------------------------------- | ---------------------------------------------------- |
| Identifiers, comments, docstrings                 | The framing, profiles and nudges fed to the model    |
| Exceptions, log lines, CLI help                   | The OpenSLR phrases and the benchmark test sentences |
| Streamlit labels and every string on screen       | The Whisper `initial_prompt`                         |
| Documentation, this file, commit messages         | Voice ids (`es-AR-TomasNeural`) and `Agente N`       |

This is the opposite way round from a site with Spanish visitors. Here Spanish is
not the interface — it is **the subject**. The assistant speaks Rioplatense
Spanish, the corpus is Rioplatense Spanish, and the prompts are the instrument
that produces it. The numbers in `RESULTS.md` were measured with those exact
words: change them and the benchmark is no longer reproducible, whatever the diff
looks like.

**Never run a find-and-replace over the prompt constants.** Renaming identifiers
during the translation swept through `FRAMING` and `NUDGES` and turned
«volvé al tema» into «volvé al topic» — six lines of Spanish prose, buried in a
diff full of legitimate renames, that no reviewer would have caught.
`tests/test_simulator.py` now guards the placeholders and the spelling. If those
tests fail, you did exactly that.

## Before you push

```bash
make check     # lint, types, tests with coverage — the same three CI runs
make leaks     # gitleaks over the tree and the whole history, plus your wordlist
git config core.hooksPath .githooks   # once, so the leak check runs before each commit
```

**Coverage is enforced at 100%** — lines and branches — over everything except
`fluent_speak/ui/`. That is the logic, and it is where a mistake is silent: a WER
averaged over the wrong denominator, a turn lost on the channel, VRAM attributed
to the wrong model. Each of those looks plausible and is wrong, and none of them
shows up as a crash.

The Streamlit layer is outside the gate — coverage and mypy both — because it is
drawn, not computed: what it does is visible in a browser, and asserting on the
HTML streamlit emits would be testing streamlit.

If a change to the logic cannot be covered, that is a sign the logic wants
restructuring, not that the threshold wants lowering. Three defensive branches
turned out to be unreachable rather than untested and were restructured for it:
the private channel helpers take the client their callers already hold, and
`run_voice` honours an explicit empty list of phrases. There is not a single
`# pragma: no cover` in the tree, and it is worth keeping it that way.

**The suite runs in about a second with no models, no GPU and no network.** That
is a property worth protecting, not an accident. Every third-party import happens
**inside** a method or a lazy `_get_*()`; an adapter that imports its SDK at module
scope breaks the slim Docker image and the suite for everyone. CI asserts torch is
absent from the test environment for exactly that reason. Do not add heavy extras
to the CI install to make something pass.

## What the code knows that you might not

- **`heard = turn.understood` in `simulate()` is the whole exercise.** What travels
  between two agents is what the other one *understood*, not what was said — so
  transcription error accumulates along the conversation. Do not "fix" it to pass
  `said`.
- **Module 4's latency metric is time to first complete sentence**, not first
  token: module 3 cannot start speaking until there is a full stop.
- **Do not prime the transcriber with the phrases being measured.** Passing the
  test vocabulary as `initial_prompt` inflates every voice and compresses the
  differences between them. `RESULTS.md` reports both the primed and unprimed
  numbers for exactly this reason, and the voice page carries the warning.
- **VRAM has to be read from `/api/ps` filtered by model name** (normalising
  `:latest`), with models unloaded between measurements. Summing everything loaded
  attributes the whole GPU to whichever model is being measured.
- **Ollama's `"think": false` does not disable reasoning** — it stops separating
  it, and the monologue lands in the reply, in English, on its way to the speaker.
  Omitting the field routes it to `message.thinking` instead.
- **piper ignores `speed`** unless it is passed as
  `SynthesisConfig(length_scale=1/speed)`.
- **`config/` has to stay mounted.** Without it every `Config.load("config/…")`
  silently falls back to defaults — the transcriber ran a whole benchmark with no
  `initial_prompt` and nobody noticed until the numbers looked wrong.

### The Redis contract — the parts that bite

These four were all real bugs. They look like details and they are not:

- **`rescue_stale()` is called by the page on every rerun**, not only by the
  simulator on startup. A conversation that was just requested is `queued` and has
  **no heartbeat yet** — nobody has picked it up. Without `QUEUE_GRACE_S` the page
  killed the conversation the user had just started, half a second before the
  simulator got to it. That grace period is the fix; keep it.
- **`Channel.deleted(ident)`** exists because `publish()` and `finish()` refusing
  to write is not the same as stopping. Deleting a conversation while it ran left
  the loop thinking and speaking into the void, holding the GPU and leaving the
  next job queued behind it.
- **`start()` merges into the stored state, it does not replace it.** The worker
  only knows four fields; writing just those erased the nudge, the closing phrase
  and both profiles.
- **The heartbeat has a TTL.** `busy()` ignores a `running` conversation with no
  heartbeat, which is what stops a dead simulator from blocking every future
  conversation forever.

### Streamlit notes

- `@st.cache_resource` must cache **only the Redis connection**, never the
  `Channel` object. Caching the instance means the page keeps an object of the old
  class after any edit to `channel.py`, and you get `AttributeError` on a method
  you just wrote.
- A fragment cannot re-evaluate its own `run_every`. When the state changes, the
  page needs a full `st.rerun(scope="app")`.
- Autoplay only works from a user gesture **in the same document**; a component
  iframe does not inherit it. That is why the chained player is
  `st.audio(autoplay=True)` in the main document.
- The page files live in `ui/views/` and not `ui/pages/`. A `pages/` directory
  next to the entry script is a magic name in Streamlit, and having it compete
  with the explicit `st.navigation` is a confusion nobody needs.

### Docker

`./src` and `./config` are mounted, so edits take effect without rebuilding.
**But Python caches modules**: after touching anything under `src/`,
`docker compose restart app simulator`. Half a day was lost to containers running
pre-translation code.

`app` and `simulator` share the image; `ollama` and `redis` are separate services.
Models live in named volumes, never baked in.

## Secrets, and what must not be published

There are no credentials in here and no reason for that to change. `.env` holds
the host's UID and GID for compose, nothing else, and `tools/check-leaks.sh`
fails if it is ever versioned.

Names that should never appear go in `.leakwords.local`, which is not versioned.
Inside the repository, that list would be the leak — which is also why
`.gitleaks.toml` carries only generic patterns.

## Known state

- **Module 1, the recorder, does not exist.** Everything downstream is fed from
  files or from the simulator.
- **The simulator's profiles do not do their job yet.** *El que quiere cerrar*
  closes subtopics instead of forcing the decision, and with a single idea on the
  table "descarten sin piedad" pushes the other one to invent proposals to reject.
  Both observed across two runs.
- **Transcripts are written when the conversation ends, not as it goes.** A
  finished conversation only lives in Redis under a 24 h TTL.
- **Proper nouns are module 2's blind spot**: "Stripe" became "Constraip",
  "Contraip" and "Contraib" across four turns, and both agents carried on
  discussing the invented provider. WER stays low because it is one word among
  many — which is exactly why WER alone does not tell you the conversation broke.
- **Three CSS selectors in the simulator page point at widget keys that no longer
  exist** (`start`, `list-foot`, `help-agents`). They are inert, and were renamed
  rather than deleted during the translation.
