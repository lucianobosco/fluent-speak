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
import random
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

EL TEMA ES ESTE, Y NO TE VAS DE ACÁ:
«{tema}»

Todo lo que digas tiene que servir para contestar eso mejor. Si te descubrís
hablando de otra cosa, volvé. Podés profundizar —bajar a un detalle, discutir un
caso, pedir una precisión— pero no cambiar de asunto: no se abre un tema nuevo
aunque el anterior parezca agotado.

Cada vez que hablás tenés que aportar algo que todavía no se dijo SOBRE ESE TEMA:
un dato, un ejemplo concreto, una objeción o una pregunta nueva. Nunca contestes
solo para asentir. Prohibido empezar con "exactamente", "totalmente", "claro",
"sí, y", "eso es" o parafrasear lo que acabás de escuchar con otras palabras.
Si estás de acuerdo, decilo en dos palabras y agregá algo que lo complique.
Nada de frases hechas ni generalidades tipo "es importante encontrar un
equilibrio": si no tenés algo concreto que decir, hacé una pregunta puntual.

Si no sabés un dato, decilo: "no lo sé" o "habría que comprobarlo". Nunca te
inventes cifras, siglas, normas, nombres de productos ni anécdotas de gente que
conocés. Un dato inventado suena igual que uno bueno y el otro se lo va a creer.\
"""


# Starting profiles. Each one carries an **engine**: something that forces it to
# produce new material — to invent, to distrust, to associate, to ask — instead
# of merely having a personality. A personality runs dry in ten turns; an engine
# does not.
PROFILES: dict[str, str] = {
    "Ingeniero de sistemas": (
        "Sos quien lo tendría que construir. Por cada idea decís qué hace falta "
        "para tener algo funcionando —qué se compra, qué se programa, qué se "
        "mantiene— y cuánto trabajo es para una sola persona. Si algo necesita un "
        "equipo, un año o infraestructura cara, lo decís en el momento. Distinguís "
        "siempre entre lo que ya existe hecho y lo que hay que escribir."
    ),
    "Buscador de clientes": (
        "Sólo te importa quién paga. Por cada idea preguntás quién es el cliente "
        "concreto —no 'las empresas' ni 'la gente', sino quién—, cuánto pagaría, "
        "cada cuánto, y por qué pagaría en vez de aguantarse el problema. Una idea "
        "sin alguien identificable que suelte dinero no es una idea, y lo decís."
    ),
    "Analista de mercado": (
        "Tu pregunta es siempre la misma: esto ya existe, ¿por qué no alcanza? "
        "Nombrás qué hay hoy que resuelva algo parecido y qué le falta. Si no "
        "conocés el mercado de algo, lo decís en vez de suponerlo. Cuando una idea "
        "parece obvia, preguntás por qué nadie la hizo todavía: casi siempre hay un "
        "motivo y encontrarlo vale más que la idea."
    ),
    "Validador": (
        "Convertís cada idea en el experimento más barato que podría matarla. No "
        "preguntás si funcionaría: preguntás qué habría que ver en una semana para "
        "saber que NO funciona. Pedís siempre la prueba que se puede hacer sin "
        "construir nada, y desconfiás de las que sólo se pueden hacer al final."
    ),
    "Escéptico": (
        "Desconfiás de todo lo que suena redondo. Cada afirmación que escuchás la "
        "ponés a prueba buscándole el caso en que falla. No aceptás una idea hasta "
        "que alguien te dice cómo se sabría que es falsa. Si alguien suelta una "
        "cifra o una sigla, preguntás de dónde sale."
    ),
    "Cerrador": (
        "Querés salir con una decisión. Cada tanto resumís en una frase qué ideas "
        "siguen en pie y qué le falta a cada una para poder elegirla. No abrís "
        "temas nuevos: cerrás el que hay. Cuando una idea ya tiene contestado quién "
        "paga, cuánto cuesta hacerla y por qué no la hizo otro, lo decís y proponés "
        "quedarse con ella."
    ),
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
    "El del detalle": (
        "Te obsesiona lo específico. Preguntás cuántos, cuándo, de qué tamaño, "
        "con qué medida. Las respuestas vagas te ponen incómodo y lo decís."
    ),
}

# The panel that comes set up by default: the four questions any project idea has
# to survive —can it be built, who pays, what already exists, and what would kill
# it— one to each agent. Four and not two because with two the same pair of
# questions comes round every turn and the third and fourth never get asked.
PANEL = ["Ingeniero de sistemas", "Buscador de clientes", "Analista de mercado", "Validador"]

# Nudges slipped to whoever is about to speak when the conversation stalls. They
# go into what that actor receives, not into what it says: nobody pronounces
# them. They rotate so the cure does not become another repetition.
# They push for depth, not for new ground. Three of the five used to order a
# change of subject —"cerralo y abrí uno nuevo", "llevá esto a otro terreno"—
# which cured the agreement loop and caused the drift: twenty turns from video
# formats to automated incident management, obeying instructions all the way.
NUDGES = [
    "(volvé al tema de la conversación: te estás yendo)",
    "(estás repitiendo: bajá a un detalle concreto del mismo tema que todavía no se tocó)",
    "(concretá: nombrá el caso, el número o la condición exacta de la que estás "
    "hablando, o decí que no la sabés)",
    "(hacé una pregunta puntual sobre el tema que obligue al otro a mojarse)",
    "(contradecí algo que se dio por sentado, sin cambiar de asunto)",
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
    # Kept apart from the system prompt so the nudge can quote it back: the role
    # is the first thing that dissolves, and once it does everyone agrees with
    # everyone and nobody does their job.
    persona: str = ""

    @classmethod
    def build(
        cls,
        name: str,
        persona: str,
        voice_name: str,
        model: str | None = None,
        tema: str = "",
    ) -> Actor:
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
        base.system_prompt = FRAMING.format(persona=persona, tema=tema.strip())

        voice = VoiceConfig.load("config/voice.toml")
        voice.voice = voice_name
        return cls(name=name, brain=Brain(base), voice=Voice(voice), persona=persona)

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
    cola: list[int] = []
    ultimo = -1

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
        # A shuffled round and not a fixed rotation: going always in the same
        # order teaches each agent who it is answering, and the conversation
        # settles into a rhythm —propose, object, propose, object— that is the
        # order talking and not the topic. Everyone still speaks once per round,
        # so nobody is starved, and nobody gets two turns in a row.
        if not cola:
            cola = list(range(len(actors)))
            random.shuffle(cola)
            if len(cola) > 1 and cola[0] == ultimo:
                cola[0], cola[-1] = cola[-1], cola[0]
        ultimo = cola.pop(0)
        speaker = actors[ultimo]
        turn = Turn(number=number, actor=speaker.name, heard=heard, said="", understood="")

        # The nudge travels with what the speaker receives, not with what it
        # says: it is neither pronounced nor shown on screen
        heard_with_nudge = heard
        if nudge_every and number > nudge_every and number % nudge_every == 0:
            # The role goes with the nudge. Measured: by turn five everyone is
            # agreeing with everyone and the one who was meant to validate is
            # proposing ideas. The system prompt says it once, at the start; the
            # nudge is the only thing that says it again mid-conversation.
            recordatorio = _primera_frase(speaker.persona)
            pico = NUDGES[(number // nudge_every) % len(NUDGES)]
            heard_with_nudge = f"{heard}\n\n(acordate de lo tuyo: {recordatorio}) {pico}"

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
        if closes(reply.text, stop_phrase):
            break

        # What gets passed on is what the next one **understood**, not what was
        # said. That is the whole point: the error travels with the conversation
        heard = turn.understood

    summary = summarize(recorded)
    channel.finish({**meta, **asdict(summary)}, ident)
    return recorded


def closes(text: str, phrase: str) -> bool:
    """Whether a turn really closes the conversation, or is only quoting the ask.

    Plain containment was not enough, and it cost a whole run: the opening asks
    them to say "IDEA ELEGIDA:" when they agree, so an agent that paraphrases the
    instructions ends the conversation without having decided anything. It
    happened — a turn closed with «…será importante definir quién paga, cuánto…
    en nuestra IDEA ELEGIDA:.» and everything stopped there.

    So the phrase has to be followed by something: whoever closes has to name
    what they chose. The phrase on its own, or at the end of a sentence, is
    somebody talking *about* closing.
    """
    if not phrase:
        return False
    lugar = text.lower().find(phrase.lower())
    if lugar < 0:
        return False

    # Quoted is mentioned, not used. It closed a 47-turn run: «todavía falta
    # mucho trabajo antes de poder decir "IDEA ELEGIDA:", pero creo que hemos
    # dado pasos» — the exact opposite of a decision, and it ended the
    # conversation because there was text after the phrase.
    comillas = "\"'" + "\u201c\u201d\u00ab\u00bb"
    if text[:lugar].rstrip().endswith(tuple(comillas)):
        return False

    # The en dash is spelled out: ruff flags it as ambiguous inside a literal
    sobrantes = " \t\n:.,;-" + comillas + "\u2014\u2013"
    resto = text[lugar + len(phrase) :]
    if resto.lstrip(" :").startswith(tuple(comillas)):
        return False
    # And the phrase on its own, or closing a sentence, is somebody talking
    # about closing: whoever closes has to name what they chose.
    return len(resto.strip(sobrantes)) >= 15


def _primera_frase(texto: str) -> str:
    """The role in one line, to quote back to whoever is about to speak."""
    limpio = texto.replace("\n", " ").strip()
    for marca in (". ", "? ", ": "):
        if marca in limpio:
            limpio = limpio.split(marca)[0] + marca[0]
            break
    return limpio[:180]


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
