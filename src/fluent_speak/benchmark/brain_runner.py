"""Benchmark de la caja 4.

Lo que hace fluida una conversación no es la calidad de la respuesta —eso no
tiene métrica— sino tres cosas que sí se pueden medir:

1. **Cuándo se puede empezar a hablar.** No el primer token: la caja 3 necesita
   una frase entera. Ese es el número que manda.
2. **Si la respuesta se puede pronunciar.** Una lista con viñetas o un bloque de
   código es inservible dicho en voz alta, por bueno que sea el contenido.
3. **Si sobrevive al viaje de vuelta.** Se sintetiza la respuesta con la caja 3
   y se transcribe con la caja 2: un modelo que contesta con identificadores en
   código saca un WER horrible aunque el texto esté bien.

La entrada no es texto limpio: son frases pasadas por la caja 3 y transcritas
con la caja 2, con los errores que eso deja. Es lo que va a recibir de verdad.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from fluent_speak.benchmark.wer import word_error_rate
from fluent_speak.brain import Brain, BrainConfig, is_speakable
from fluent_speak.transcriber import Transcriber, TranscriberConfig
from fluent_speak.voice import Voice, VoiceConfig

# Lo que se le va a decir al cerebro. Mezcla preguntas técnicas, ambigüedades y
# una frase deliberadamente mal dicha, porque el transcriptor va a entregar de
# todo y el modelo tiene que aguantarlo sin descarrilar.
# Dieciséis y no ocho: la disciplina de formato es una proporción, y con ocho
# turnos cada respuesta mal formada vale doce puntos. Entre dos pasadas seguidas
# eso movía a un modelo del 88% al 100% sin que hubiera cambiado nada.
FRASES = [
    "¿Me explicás qué es una lista por comprensión en Python?",
    "Se me cayó el deploy y no sé por dónde empezar a mirar.",
    "¿Conviene meter un índice en esa tabla o es peor el remedio?",
    "Contame en dos frases qué hace un pull request.",
    "El test pasa en local pero falla en el pipeline, ¿qué mirarías?",
    "¿Cuál es la diferencia entre una lista y una tupla?",
    "No entiendo el error, dice que el bucket no existe pero yo lo veo.",
    "Dale, y si en vez de tocar la caché arreglamos la consulta.",
    "¿Por qué me conviene usar un entorno virtual y no instalar todo global?",
    "Tengo una función de doscientas líneas, ¿la parto o la dejo?",
    "Explicame para qué sirve un índice compuesto.",
    "Me pidieron que documente la API, ¿por dónde arranco?",
    "¿Qué diferencia hay entre autenticar y autorizar?",
    "El contenedor levanta pero la aplicación no responde en el puerto.",
    "Contame qué es una condición de carrera con un ejemplo corto.",
    "¿Vale la pena migrar a la versión nueva ahora o espero?",
]

CACHE_ENTRADAS = Path("data/entradas_sucias.json")


@dataclass
class BrainResult:
    """Lo que salió de medir un modelo."""

    model: str
    engine: str = "ollama"
    first_sentence_median_s: float = 0.0
    first_sentence_worst_s: float = 0.0
    tokens_per_s: float = 0.0
    vram_mb: int = 0
    discipline: float = 0.0
    speakable_wer: float = 0.0
    turns: int = 0
    load_s: float = 0.0
    error: str | None = None
    samples: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.model


def dirty_inputs(
    voice: Voice,
    transcriber: Transcriber,
    *,
    phrases: list[str] | None = None,
    cache: Path | None = CACHE_ENTRADAS,
) -> list[dict]:
    """Genera la entrada sucia: frase → caja 3 → caja 2 → lo que salga.

    Se guarda en disco porque no depende del modelo que se esté midiendo, y
    porque comparar modelos con entradas distintas no compararía nada.
    """
    if cache and cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))

    frases = phrases or FRASES
    entradas = []
    for frase in frases:
        habla = asyncio.run(voice.say(frase))
        oido = asyncio.run(transcriber.transcribe(habla.audio))
        entradas.append(
            {
                "dicho": frase,
                "entendido": oido.text.strip(),
                "wer": round(word_error_rate(frase, oido.text).wer, 4),
            }
        )

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(entradas, ensure_ascii=False, indent=2), encoding="utf-8")
    return entradas


def run_brain(
    config: BrainConfig,
    inputs: list[dict],
    voice: Voice,
    transcriber: Transcriber,
) -> BrainResult:
    """Mide un modelo: lo hace conversar y comprueba que se pueda hablar con él.

    Cada entrada es un turno nuevo, sin historial arrastrado: se mide el modelo,
    no cuánto aguanta una conversación larga.
    """
    import time

    resultado = BrainResult(model=config.model, engine=config.engine)

    try:
        cerebro = Brain(config)
        inicio = time.monotonic()
        cerebro.warm_up()
        resultado.load_s = time.monotonic() - inicio
        resultado.vram_mb = _vram_del_motor(cerebro)

        primeras: list[float] = []
        disciplinadas = 0
        wers: list[float] = []

        for entrada in inputs:
            cerebro.forget()
            respuesta = asyncio.run(cerebro.think(entrada["entendido"]))

            pasa, motivos = is_speakable(respuesta.text)
            disciplinadas += int(pasa)
            primeras.append(respuesta.first_sentence_s)

            # Decibilidad: la respuesta va y vuelve por las cajas 3 y 2
            devuelto = ""
            wer = 0.0
            if respuesta.text.strip():
                habla = asyncio.run(voice.say(respuesta.text))
                devuelto = asyncio.run(transcriber.transcribe(habla.audio)).text
                wer = word_error_rate(respuesta.text, devuelto).wer
                wers.append(wer)

            resultado.turns += 1
            resultado.samples.append(
                {
                    "entrada": entrada["entendido"],
                    "respuesta": respuesta.text,
                    "primera_frase_s": round(respuesta.first_sentence_s, 3),
                    "tokens_por_s": round(respuesta.tokens_per_s, 1),
                    "disciplina": "" if pasa else ", ".join(motivos),
                    "wer_decible": round(wer, 4),
                    "entendido_de_vuelta": devuelto.strip(),
                }
            )

        if resultado.turns:
            resultado.first_sentence_median_s = median(primeras)
            resultado.first_sentence_worst_s = max(primeras)
            resultado.discipline = disciplinadas / resultado.turns
            resultado.speakable_wer = sum(wers) / len(wers) if wers else 0.0
            resultado.tokens_per_s = cerebro.diagnostics.tokens_per_s
    except Exception as exc:  # noqa: BLE001 - un modelo roto no corta el barrido
        resultado.error = f"{type(exc).__name__}: {exc}"
    finally:
        _descargar(config)

    return resultado


def _descargar(config: BrainConfig) -> None:
    """Saca el modelo de la GPU al terminar con él.

    Sin esto el siguiente arranca con la tarjeta medio ocupada y mide peor de lo
    que es, que fue justo lo que pasó la primera vez.
    """
    from fluent_speak.brain.engines import build

    motor = build(config)
    soltar = getattr(motor, "unload", None)
    if callable(soltar):
        soltar()


def _vram_del_motor(cerebro: Brain) -> int:
    """La VRAM la dice Ollama, que sabe qué tiene cargado; nvidia-smi mediría
    también al transcriptor, que está en la misma GPU."""
    motor = cerebro._engine
    medir = getattr(motor, "vram_mb", None)
    return medir() if callable(medir) else 0


def pick_winner(
    results: list[BrainResult],
    *,
    max_first_sentence_s: float = 1.0,
    min_discipline: float = 0.90,
    max_wer: float = 0.05,
) -> tuple[BrainResult | None, str]:
    """Tres filtros duros y, de lo que quede, el más rápido en poder hablar.

    A igualdad de espera, el que menos VRAM ocupe.
    """
    validos = [r for r in results if r.error is None and r.turns > 0]
    if not validos:
        return None, "Ningún modelo llegó a ejecutarse."

    aptos = [
        r
        for r in validos
        if r.first_sentence_median_s <= max_first_sentence_s
        and r.discipline >= min_discipline
        and r.speakable_wer <= max_wer
    ]
    if not aptos:
        return None, _por_que_no_clasificó(validos, max_first_sentence_s, min_discipline, max_wer)

    ganador = min(aptos, key=lambda r: (round(r.first_sentence_median_s, 2), r.vram_mb))
    return ganador, (
        f"{ganador.label}: {ganador.first_sentence_median_s:.2f}s hasta la primera frase, "
        f"{ganador.discipline:.0%} de disciplina de formato y {ganador.speakable_wer:.1%} de WER "
        f"de decibilidad. Es el más rápido en poder hablar de los {len(aptos)} que pasan los tres "
        f"filtros; {len(validos) - len(aptos)} quedaron fuera."
    )


def _por_que_no_clasificó(
    validos: list[BrainResult], max_s: float, min_disc: float, max_wer: float
) -> str:
    """Cuando no clasifica ninguno, decir en qué falló cada uno."""
    partes = []
    for r in sorted(validos, key=lambda r: r.first_sentence_median_s):
        fallos = []
        if r.first_sentence_median_s > max_s:
            fallos.append(f"{r.first_sentence_median_s:.2f}s")
        if r.discipline < min_disc:
            fallos.append(f"{r.discipline:.0%} de disciplina")
        if r.speakable_wer > max_wer:
            fallos.append(f"{r.speakable_wer:.1%} de WER")
        partes.append(f"{r.label} ({', '.join(fallos)})")
    return (
        f"Ninguno pasa los tres filtros ({max_s:.1f}s, {min_disc:.0%} de disciplina, "
        f"{max_wer:.0%} de WER). En qué falla cada uno: " + "; ".join(partes) + "."
    )


def save(results: list[BrainResult], path: str | Path) -> Path:
    destino = Path(path)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        json.dumps(
            {
                "fecha": datetime.now(UTC).isoformat(timespec="seconds"),
                "resultados": [asdict(r) for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return destino


def load(path: str | Path) -> list[BrainResult]:
    crudo = json.loads(Path(path).read_text(encoding="utf-8"))
    return [BrainResult(**r) for r in crudo.get("resultados", [])]


def default_ears_and_mouth() -> tuple[Transcriber, Voice]:
    """Las cajas 2 y 3 con su configuración elegida, que hacen de oído y de boca."""
    return (
        Transcriber(TranscriberConfig.load("config/transcriber.toml")),
        Voice(VoiceConfig.load("config/voice.toml")),
    )
