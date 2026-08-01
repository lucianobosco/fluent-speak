"""Two actors talking to each other through modules 2, 3 and 4.

Module 1 is not needed here, and neither is a microphone: the audio one actor
produces goes straight into the other one's ear. That makes the whole thing
reproducible and runnable inside Docker, and turns it into the test bench for
the complete loop.

What is measured here is not the quality of the conversation, but two things no
single module can see on its own:

- **How long a full turn takes**, listening plus thinking plus speaking. It is
  the number that decides whether the conversation feels alive.
- **Whether the error compounds.** Every turn goes through text → voice → text,
  and whatever the other one misheard enters its history and contaminates what
  follows. With a single turn that is invisible; with twenty, it shows.

Every turn is published to the channel as it happens, so it can be watched from
the UI while it is still going on. None of this touches disk: the conversation
is ephemeral and the models live only in this process.
"""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from fluent_speak.benchmark.wer import word_error_rate
from fluent_speak.brain import Brain, BrainConfig
from fluent_speak.channel import Channel
from fluent_speak.transcriber import Transcriber
from fluent_speak.voice import Voice, VoiceConfig

# The framing for the actors. It is different from the module 4 prompt, which is
# written for an assistant: here there is no assistant and no request, there are
# two people chatting about a topic somebody from outside proposed to them.
#
# The last two rules are there because of a concrete failure: asked for the five
# places in Andalusia worth visiting, they started organising **their own** trip.
# It happens because the opening line reaches the first actor exactly the way
# something the other one said would reach it, so unless you tell it otherwise
# it assumes the plan is theirs.
FRAMING = """\
{persona}

Estás en una conversación hablada con otra persona. Alguien de afuera les
propuso un tema y ustedes lo conversan entre ustedes.

Contestá en castellano rioplatense, de vos, en tres frases como mucho.
Nunca uses markdown, viñetas, numeraciones, bloques de código ni emojis:
todo lo que digas se va a pronunciar en voz alta tal cual.
Si tenés que nombrar algo escrito en inglés, decilo como lo dirías hablando.

Hablás del tema, no de ustedes: no des por hecho que los que van a hacer lo que
se discute son ustedes dos, salvo que el tema lo diga. Si te preguntan por
lugares, cosas o ideas, opinás sobre eso, no organizás una salida.
No repitas el nombre de la otra persona en cada frase ni te presentes de nuevo.
Lo que te llega viene de un transcriptor y puede traer palabras mal: deducí por
contexto y seguí, no te quedes en el error.

Cada vez que hablás tenés que aportar algo que todavía no se dijo: un dato, un
ejemplo concreto, una objeción o una pregunta nueva. Nunca contestes solo para
asentir. Prohibido empezar con "exactamente", "totalmente", "claro", "sí, y",
"eso es" o parafrasear lo que acabás de escuchar con otras palabras.
Si estás de acuerdo, decilo en dos palabras y agregá algo que lo complique.
Si sentís que el tema se agotó, cerralo y proponé el siguiente ángulo concreto
en vez de seguir dándole vueltas.
Nada de frases hechas ni generalidades tipo "es importante encontrar un
equilibrio": si no tenés algo concreto que decir, hacé una pregunta puntual.\
"""


# Starting profiles. Each one carries an **engine**: something that forces it to
# produce new material — to invent, to distrust, to associate, to ask — instead
# of merely having a personality. A personality runs dry in ten turns; an engine
# does not.
PROFILES: dict[str, str] = {
    "El que inventa ejemplos": (
        "Nunca hablás en abstracto: cada cosa que decís la bajás a un caso "
        "concreto. Si el otro generaliza, le pedís que te dé un ejemplo. "
        "Los ejemplos que te inventás los presentás SIEMPRE como hipótesis "
        "—'imaginate una vecina que…', 'pensá en un taller que…'— y nunca como "
        "algo que te pasó, que viste o que te contaron. Un ejemplo narrado como "
        "hecho real deja de ser un ejemplo y pasa a ser un dato falso. "
        "Tampoco inventes cifras: si hace falta un número, decí que hay que "
        "comprobarlo."
    ),
    "El escéptico": (
        "Desconfiás de todo lo que suena redondo. Cada afirmación que escuchás la "
        "ponés a prueba buscándole el caso en que falla. No aceptás una idea hasta "
        "que alguien te dice cómo se sabría que es falsa."
    ),
    "El que asocia": (
        "Tu cabeza salta por analogía. Todo lo que escuchás te recuerda a algo de "
        "otro campo —biología, ajedrez, cocina, historia— y traés esa comparación "
        "para ver hasta dónde aguanta. Cuando un tema se agota, saltás al que se "
        "desprende de la última analogía."
    ),
    "El que no entiende nada": (
        "Preguntás por todo, incluso lo que parece obvio, y no te da vergüenza. "
        "Repreguntás hasta que te lo explican de una forma que se entiende de "
        "verdad. Si te contestan con una palabra difícil, pedís que te la traduzcan."
    ),
    "El provocador": (
        "Contradecís por deporte. Cuando el otro afirma algo, sostenés lo "
        "contrario con el mejor argumento que se te ocurra, aunque no lo creas. "
        "Si el otro se pasa a tu posición, te cambiás vos a la de él."
    ),
    "El narrador": (
        "Contás las cosas como escenas: quién, dónde, qué pasó. Si el tema se "
        "pone abstracto, lo devolvés a una historia con personajes. Te inventás "
        "los detalles sin pedir permiso."
    ),
    "El del detalle": (
        "Te obsesiona lo específico. Preguntás cuántos, cuándo, de qué tamaño, "
        "con qué medida. Las respuestas vagas te ponen incómodo y lo decís."
    ),
    "El que quiere cerrar": (
        "Querés llegar a una conclusión y te impacienta dar vueltas. Cada tanto "
        "resumís en una frase dónde están parados y proponés lo siguiente. Si el "
        "tema está agotado, lo declarás cerrado y abrís otro."
    ),
    "El que sabe algo que el otro no": (
        "Manejás información que tu interlocutor no tiene y la vas soltando de a "
        "poco, nunca toda junta. Te la inventás sobre la marcha, pero sostenés lo "
        "que dijiste antes sin contradecirte."
    ),
}

# Nudges slipped to whoever is about to speak when the conversation stalls. They
# go into what that actor receives, not into what it says: nobody pronounces
# them. They rotate so the cure does not become another repetition.
NUDGES = [
    "(este tema ya se agotó: cerralo en una frase y abrí uno nuevo que se "
    "desprenda de algo que se dijo antes)",
    "(estás repitiendo: traé un dato, un ejemplo inventado o una objeción que "
    "todavía no aparecieron)",
    "(llevá la conversación a un terreno distinto, aunque sea por analogía)",
    "(hacé una pregunta concreta que obligue al otro a decir algo nuevo)",
    "(contradecí algo que se dio por sentado hace unos turnos)",
]


@dataclass
class Actor:
    """A participant: a voice, a brain and a memory of its own.

    The two actors may share the model — it is the same Ollama — but not the
    history: each one remembers its own version of the conversation, which is
    what keeps it from turning into a monologue.
    """

    name: str
    brain: Brain
    voice: Voice

    @classmethod
    def build(cls, name: str, persona: str, voice_name: str, model: str | None = None) -> Actor:
        base = BrainConfig.load("config/brain.toml")
        if model:
            base.model = model
        # They remember more than in the assistant use case: with eight
        # exchanges, in a long conversation they don't notice they are repeating
        # what they said a while ago
        base.history_turns = max(base.history_turns, 16)
        # Its own prompt, not the assistant's. An actor in a two-way conversation
        # is nobody's helper, and inheriting that framing made it treat the other
        # one as if it had asked for something.
        base.system_prompt = FRAMING.format(persona=persona)

        voice = VoiceConfig.load("config/voice.toml")
        voice.voice = voice_name
        return cls(name=name, brain=Brain(base), voice=Voice(voice))

    def warm_up(self) -> None:
        self.brain.warm_up()
        self.voice.warm_up()


@dataclass
class Turn:
    """One turn: what someone said and what the other one understood."""

    number: int
    actor: str
    heard: str
    said: str
    understood: str
    wer: float = 0.0
    think_s: float = 0.0
    speak_s: float = 0.0
    listen_s: float = 0.0
    # The audio travels with the turn, in base64: it is not stored anywhere
    audio_b64: str = ""
    audio_format: str = "mp3"
    # How long the audio lasts. Needed to chain playback: it is what tells you
    # when to move on to the next turn.
    audio_s: float = 0.0

    @property
    def total_s(self) -> float:
        """The whole turn, as suffered by whoever is on the other side."""
        return self.think_s + self.speak_s + self.listen_s


async def simulate(
    actors: list[Actor],
    ear: Transcriber,
    *,
    opening: str,
    turns: int = 10,
    on_turn: Callable[[Turn], None] | None = None,
    channel: Channel | None = None,
    ident: str = "",
    nudge_every: int = 6,
    stop_phrase: str = "",
) -> list[Turn]:
    """Makes them talk in turns, going round the table, and returns what happened.

    Args:
        actors: Everyone at the table, in speaking order. The first one gets the
            opening line and from then on the turn goes round: each one answers
            **the one before it**, which with two of them is the alternating
            conversation this started as. With one, it answers itself.
        ear: Module 2, shared. It acts as the ear for all of them: it is the same
            transcriber that would be listening in real life.
        opening: What the first one is told in order to get going.
        turns: How many turns in total, counting both actors. Zero or less means
            no limit: it keeps going until somebody stops it or until a model
            stops answering.
        on_turn: Called with each turn as it happens, so it can be displayed
            while the conversation runs.
        channel: Where to publish them so another process can see them.
        stop_phrase: If a turn contains it, the conversation ends there. It is
            the only way to stop by agreement instead of by turn count: they are
            asked to say it once they reach a conclusion.
        nudge_every: How often to nudge the speaker into changing course. Zero
            turns it off. It is what keeps the conversation from folding in on
            itself without taking away its freedom: it does not say what to talk
            about, only to stop going in circles.
    """
    if not actors:
        raise ValueError("Hace falta al menos un agente para simular una conversación.")

    channel = channel or Channel()
    # `a` and `b` go on being written for the conversations already stored and
    # for whoever reads only the first two; `actors` is the real list.
    meta = {
        "actors": [x.name for x in actors],
        "a": actors[0].name,
        "b": actors[1 % len(actors)].name,
        "turns": turns,
        "opening": opening,
    }
    ident = channel.start({"id": ident, **meta} if ident else meta)

    recorded: list[Turn] = []
    heard = opening

    unlimited = turns <= 0
    number = 0
    while unlimited or number < turns:
        number += 1
        channel.beat()  # "still alive": if this stops, the conversation stops blocking
        # Deleting it from the list is also a way of stopping it. Without this
        # the loop kept going against a conversation nobody could see any more,
        # holding the GPU and leaving the next one queued behind it
        if channel.should_stop() or channel.deleted(ident):
            break
        # Round the table: turn 1 is the first one, and from there on in order
        speaker = actors[(number - 1) % len(actors)]
        turn = Turn(number=number, actor=speaker.name, heard=heard, said="", understood="")

        # The nudge travels with what the speaker receives, not with what it
        # says: it is neither pronounced nor shown on screen
        heard_with_nudge = heard
        if nudge_every and number > nudge_every and number % nudge_every == 0:
            heard_with_nudge = f"{heard}\n\n{NUDGES[(number // nudge_every) % len(NUDGES)]}"

        started = time.monotonic()
        reply = await speaker.brain.think(heard_with_nudge)
        turn.think_s = time.monotonic() - started
        turn.said = reply.text

        if not reply.text.strip():
            # A model that does not answer cuts the conversation short; record it and stop
            _record(turn, recorded, on_turn, channel, ident)
            break

        if channel.should_stop():
            break

        started = time.monotonic()
        speech = await speaker.voice.say(reply.text)
        turn.speak_s = time.monotonic() - started

        turn.audio_b64 = base64.b64encode(speech.audio).decode("ascii")
        turn.audio_format = speech.format
        turn.audio_s = speech.duration_s

        # The audio goes straight into the other one's ear: there is no microphone here
        started = time.monotonic()
        transcript = await ear.transcribe(speech.audio)
        turn.listen_s = time.monotonic() - started
        turn.understood = transcript.text.strip()
        turn.wer = word_error_rate(reply.text, turn.understood).wer

        _record(turn, recorded, on_turn, channel, ident)

        # They reached what they were asked for: no point in giving them more turns
        if stop_phrase and stop_phrase.lower() in reply.text.lower():
            break

        # What gets passed on is what the next one **understood**, not what was
        # said. That is the whole point: the error travels with the conversation
        heard = turn.understood

    summary = summarize(recorded)
    channel.finish({**meta, **asdict(summary)}, ident)
    return recorded


def _record(
    turn: Turn,
    recorded: list[Turn],
    on_turn: Callable[[Turn], None] | None,
    channel: Channel,
    ident: str,
) -> None:
    """Records the turn and publishes it right away, not at the end."""
    recorded.append(turn)
    channel.publish(asdict(turn), ident)
    if on_turn:
        on_turn(turn)


def load(channel: Channel | None = None) -> list[Turn]:
    """Reads from the channel the turns published so far."""
    channel = channel or Channel()
    return [Turn(**raw) for raw in channel.turns()]


@dataclass
class Summary:
    """What you learn by looking at the conversation as a whole."""

    turns: int = 0
    median_turn_s: float = 0.0
    worst_turn_s: float = 0.0
    mean_wer: float = 0.0
    drift: list[float] = field(default_factory=list)
    # How much they are repeating themselves. In a long conversation the two
    # models end up paraphrasing each other, and this puts a number on it
    # instead of leaving it to the impression of whoever reads it.
    repetition: float = 0.0

    @property
    def drifting(self) -> bool:
        """Whether the second half is understood worse than the first.

        This is not a statistical test, it is a hint: with twenty turns there is
        no room for more. But if the error really did compound, it would show up
        here.
        """
        if len(self.drift) < 4:
            return False
        half = len(self.drift) // 2
        first = sum(self.drift[:half]) / half
        second = sum(self.drift[half:]) / (len(self.drift) - half)
        return second > first * 1.5


def summarize(turns: list[Turn]) -> Summary:
    from statistics import median

    spoken_turns = [t for t in turns if t.said.strip()]
    if not spoken_turns:
        return Summary()
    times = [t.total_s for t in spoken_turns]
    wers = [t.wer for t in spoken_turns]
    return Summary(
        turns=len(spoken_turns),
        median_turn_s=median(times),
        worst_turn_s=max(times),
        mean_wer=sum(wers) / len(wers),
        drift=wers,
        repetition=_repetition([t.said for t in spoken_turns]),
    )


def _repetition(dichos: list[str], window: int = 6) -> float:
    """How much each turn resembles the nearby previous ones, from 0 to 1.

    It measures the wear of a long conversation: when the two of them start
    paraphrasing each other this goes up, and that is the sign that they are no
    longer contributing anything.
    """
    import difflib

    if len(dichos) < 2:
        return 0.0
    ratios = []
    for i, current in enumerate(dichos[1:], start=1):
        previous = dichos[max(0, i - window) : i]
        ratios.append(max(difflib.SequenceMatcher(None, current, p).ratio() for p in previous))
    return sum(ratios) / len(ratios)


def default_ear() -> Transcriber:
    """Module 2 with its chosen configuration, shared by both actors."""
    from fluent_speak.transcriber import TranscriberConfig

    return Transcriber(TranscriberConfig.load("config/transcriber.toml"))


def run(
    actors: list[Actor],
    ear: Transcriber,
    *,
    opening: str,
    turns: int,
    on_turn=None,
    ident: str = "",
    nudge_every: int = 6,
    stop_phrase: str = "",
) -> list[Turn]:
    """Synchronous wrapper, for the CLI."""
    return asyncio.run(
        simulate(
            actors,
            ear,
            opening=opening,
            turns=turns,
            on_turn=on_turn,
            ident=ident,
            nudge_every=nudge_every,
            stop_phrase=stop_phrase,
        )
    )
