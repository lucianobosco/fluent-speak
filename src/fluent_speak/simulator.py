"""Dos actores conversando por las cajas 2, 3 y 4.

No hace falta la caja 1 ni un micrófono: el audio que produce un actor entra
directamente en el oído del otro. Eso lo vuelve reproducible y ejecutable dentro
de Docker, y lo convierte en el banco de pruebas del bucle entero.

Lo que se mide aquí no es la calidad de la charla, sino dos cosas que ninguna
caja puede ver sola:

- **Cuánto tarda un turno completo**, escuchar más pensar más hablar. Es el
  número que decide si la conversación se siente viva.
- **Si el error se acumula.** Cada turno pasa por texto → voz → texto, y lo que
  el otro entendió mal entra en su historial y contamina lo que sigue. Con un
  turno suelto eso no se ve; con veinte, sí.

Cada turno se publica en el canal según ocurre, para poder mirarlo desde la
interfaz mientras todavía está pasando. Nada de esto toca disco: la conversación
es efímera y los modelos viven solo en este proceso.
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

# El encuadre de los actores. Es distinto del prompt de la caja 4, que está
# escrito para un asistente: acá no hay asistente ni pedido, hay dos personas
# charlando de un tema que les propuso alguien de afuera.
#
# Las dos últimas reglas están por un fallo concreto: preguntándoles los cinco
# lugares de Andalucía para visitar, se ponían a organizar **su propio** viaje.
# Pasa porque la frase de apertura le llega al primero igual que le llegaría lo
# que dijo el otro, así que sin decírselo asume que el plan es de ellos.
ENCUADRE = """\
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


# Perfiles de arranque. Cada uno lleva un **motor**: algo que lo obliga a
# producir material nuevo —inventar, desconfiar, asociar, preguntar— en vez de
# limitarse a tener un carácter. Un carácter se agota en diez turnos; un motor
# no.
PERFILES: dict[str, str] = {
    "El que inventa ejemplos": (
        "Nunca hablás en abstracto: cada cosa que decís la bajás a un caso "
        "concreto que te inventás en el momento, con nombres, cifras y detalles. "
        "Si el otro generaliza, le pedís que te dé un ejemplo."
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

# Empujones que se le meten al que habla cuando la charla se estanca. Van en lo
# que recibe, no en lo que se dice: nadie los pronuncia. Rotan para que el
# remedio no se vuelva otra repetición.
EMPUJONES = [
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
    """Un participante: una voz, un cerebro y su propia memoria.

    Los dos actores pueden compartir el modelo —es el mismo Ollama— pero no el
    historial: cada uno recuerda su versión de la charla, que es lo que hace que
    la conversación no sea un monólogo.
    """

    name: str
    brain: Brain
    voice: Voice

    @classmethod
    def build(cls, name: str, persona: str, voice_name: str, model: str | None = None) -> Actor:
        base = BrainConfig.load("config/brain.toml")
        if model:
            base.model = model
        # Recuerdan más que en el uso de asistente: con ocho intercambios, en una
        # charla larga no se dan cuenta de que están repitiendo lo de hace un rato
        base.history_turns = max(base.history_turns, 16)
        # Prompt propio, no el del asistente. Un actor en una charla de dos no
        # es el ayudante de nadie, y heredar ese encuadre le hacía tratar al
        # otro como si le hubiera pedido algo.
        base.system_prompt = ENCUADRE.format(persona=persona)

        voz = VoiceConfig.load("config/voice.toml")
        voz.voice = voice_name
        return cls(name=name, brain=Brain(base), voice=Voice(voz))

    def warm_up(self) -> None:
        self.brain.warm_up()
        self.voice.warm_up()


@dataclass
class Turn:
    """Un turno: lo que uno dijo y lo que el otro entendió."""

    numero: int
    actor: str
    escuchado: str
    dicho: str
    entendido: str
    wer: float = 0.0
    pensar_s: float = 0.0
    hablar_s: float = 0.0
    escuchar_s: float = 0.0
    # El audio viaja con el turno, en base64: no se guarda en ningún sitio
    audio_b64: str = ""
    audio_format: str = "mp3"
    # Cuánto dura el audio. Hace falta para encadenar la reproducción: es lo que
    # dice cuándo toca pasar al turno siguiente.
    audio_s: float = 0.0

    @property
    def total_s(self) -> float:
        """El turno completo, tal como lo sufre quien está del otro lado."""
        return self.pensar_s + self.hablar_s + self.escuchar_s


async def simulate(
    a: Actor,
    b: Actor,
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
    """Los hace hablar por turnos alternos y devuelve lo que pasó.

    Args:
        a: Quien arranca.
        b: Quien contesta.
        ear: La caja 2, compartida. Hace de oído de los dos: es el mismo
            transcriptor el que estaría escuchando en la vida real.
        opening: Lo que se le dice al primero para empezar.
        turns: Cuántos turnos en total, contando los dos actores. Cero o menos
            es sin límite: sigue hasta que alguien la pare o hasta que un
            modelo deje de contestar.
        on_turn: Se llama con cada turno según ocurre, para poder ir mostrando.
        channel: Por dónde publicarlos para que los vea otro proceso.
        stop_phrase: Si un turno la contiene, la conversación termina ahí. Es
            lo único que permite parar por acuerdo en vez de por número de
            turnos: se les pide que la digan cuando lleguen a una conclusión.
        nudge_every: Cada cuántos turnos empujar al que habla a cambiar de
            tercio. Cero lo apaga. Es lo que evita que la charla se cierre
            sobre sí misma sin quitarle libertad: no dice de qué hablar, solo
            que deje de dar vueltas.
    """
    canal = channel or Channel()
    ident = canal.start(
        {"id": ident, "a": a.name, "b": b.name, "turnos": turns, "apertura": opening}
        if ident
        else {"a": a.name, "b": b.name, "turnos": turns, "apertura": opening}
    )

    registrados: list[Turn] = []
    quien, otro = a, b
    escuchado = opening

    sin_limite = turns <= 0
    numero = 0
    while sin_limite or numero < turns:
        numero += 1
        canal.latir()  # "sigo vivo": si esto para, la charla deja de bloquear
        if canal.should_stop():
            break
        turno = Turn(numero=numero, actor=quien.name, escuchado=escuchado, dicho="", entendido="")

        # El empujón viaja con lo que recibe, no con lo que se dice: no se
        # pronuncia ni aparece en la pantalla
        oido_con_empujon = escuchado
        if nudge_every and numero > nudge_every and numero % nudge_every == 0:
            oido_con_empujon = (
                f"{escuchado}\n\n{EMPUJONES[(numero // nudge_every) % len(EMPUJONES)]}"
            )

        inicio = time.monotonic()
        respuesta = await quien.brain.think(oido_con_empujon)
        turno.pensar_s = time.monotonic() - inicio
        turno.dicho = respuesta.text

        if not respuesta.text.strip():
            # Un modelo que no contesta corta la conversación; se anota y se para
            _anotar(turno, registrados, on_turn, canal, ident)
            break

        inicio = time.monotonic()
        habla = await quien.voice.say(respuesta.text)
        turno.hablar_s = time.monotonic() - inicio

        turno.audio_b64 = base64.b64encode(habla.audio).decode("ascii")
        turno.audio_format = habla.format
        turno.audio_s = habla.duration_s

        # El audio entra directo en el oído del otro: aquí no hay micrófono
        inicio = time.monotonic()
        oido = await ear.transcribe(habla.audio)
        turno.escuchar_s = time.monotonic() - inicio
        turno.entendido = oido.text.strip()
        turno.wer = word_error_rate(respuesta.text, turno.entendido).wer

        _anotar(turno, registrados, on_turn, canal, ident)

        # Llegaron a donde se les pidió: no tiene sentido seguir dándoles turnos
        if stop_phrase and stop_phrase.lower() in respuesta.text.lower():
            break

        # Lo que pasa al siguiente es lo que **entendió**, no lo que se dijo.
        # Ahí está la gracia: el error viaja con la conversación
        escuchado = turno.entendido
        quien, otro = otro, quien

    resumen = summarize(registrados)
    canal.finish({"a": a.name, "b": b.name, **asdict(resumen)}, ident)
    return registrados


def _anotar(
    turno: Turn,
    registrados: list[Turn],
    on_turn: Callable[[Turn], None] | None,
    canal: Channel,
    ident: str,
) -> None:
    """Anota el turno y lo publica en el momento, no al final."""
    registrados.append(turno)
    canal.publish(asdict(turno), ident)
    if on_turn:
        on_turn(turno)


def load(channel: Channel | None = None) -> list[Turn]:
    """Lee del canal los turnos publicados hasta ahora."""
    canal = channel or Channel()
    return [Turn(**crudo) for crudo in canal.turns()]


@dataclass
class Summary:
    """Lo que se aprende mirando la conversación entera."""

    turns: int = 0
    median_turn_s: float = 0.0
    worst_turn_s: float = 0.0
    mean_wer: float = 0.0
    drift: list[float] = field(default_factory=list)
    # Cuánto se están repitiendo. En una charla larga los dos modelos terminan
    # parafraseándose, y esto lo pone en un número en vez de dejarlo a la
    # impresión de quien lee.
    repeticion: float = 0.0

    @property
    def acumula_error(self) -> bool:
        """Si la segunda mitad se entiende peor que la primera.

        No es una prueba estadística, es un indicio: con veinte turnos no da
        para más. Pero si el error se acumulara de verdad, se vería aquí.
        """
        if len(self.drift) < 4:
            return False
        mitad = len(self.drift) // 2
        primera = sum(self.drift[:mitad]) / mitad
        segunda = sum(self.drift[mitad:]) / (len(self.drift) - mitad)
        return segunda > primera * 1.5


def summarize(turnos: list[Turn]) -> Summary:
    from statistics import median

    hablados = [t for t in turnos if t.dicho.strip()]
    if not hablados:
        return Summary()
    tiempos = [t.total_s for t in hablados]
    wers = [t.wer for t in hablados]
    return Summary(
        turns=len(hablados),
        median_turn_s=median(tiempos),
        worst_turn_s=max(tiempos),
        mean_wer=sum(wers) / len(wers),
        drift=wers,
        repeticion=_repeticion([t.dicho for t in hablados]),
    )


def _repeticion(dichos: list[str], ventana: int = 6) -> float:
    """Cuánto se parece cada turno a los anteriores cercanos, de 0 a 1.

    Mide el desgaste de una charla larga: cuando los dos empiezan a
    parafrasearse esto sube, y es la señal de que ya no están aportando nada.
    """
    import difflib

    if len(dichos) < 2:
        return 0.0
    parecidos = []
    for i, actual in enumerate(dichos[1:], start=1):
        previos = dichos[max(0, i - ventana) : i]
        parecidos.append(max(difflib.SequenceMatcher(None, actual, p).ratio() for p in previos))
    return sum(parecidos) / len(parecidos)


def default_ear() -> Transcriber:
    """La caja 2 con su configuración elegida, compartida por los dos actores."""
    from fluent_speak.transcriber import TranscriberConfig

    return Transcriber(TranscriberConfig.load("config/transcriber.toml"))


def run(
    a: Actor,
    b: Actor,
    ear: Transcriber,
    *,
    opening: str,
    turns: int,
    on_turn=None,
    ident: str = "",
    nudge_every: int = 6,
    stop_phrase: str = "",
) -> list[Turn]:
    """Envoltorio síncrono, para la CLI."""
    return asyncio.run(
        simulate(
            a,
            b,
            ear,
            opening=opening,
            turns=turns,
            on_turn=on_turn,
            ident=ident,
            nudge_every=nudge_every,
        )
    )
