"""Benchmark de la caja 3.

La calidad de una voz no se puede medir sola, pero la **inteligibilidad** sí:
se sintetiza un texto conocido, se transcribe de vuelta con la caja 2 y se mide
el WER contra el original. Si el transcriptor no entiende la voz, una persona
tampoco va a entenderla bien.

Lo que esto no mide es si suena natural o robótica. Para eso se guardan las
muestras y se escuchan.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from fluent_speak.benchmark.runner import vram_used_mb
from fluent_speak.benchmark.wer import normalize, word_error_rate
from fluent_speak.transcriber import Transcriber, TranscriberConfig
from fluent_speak.voice import Voice, VoiceConfig

# Frases con vocabulario técnico y voseo: es lo que se va a decir de verdad
# Mitad afirmaciones con vocabulario técnico, que es donde se rompe el WER, y
# mitad preguntas, que el WER no juzga pero el oído sí: una voz que no levanta
# la entonación al final suena a robot aunque se la entienda perfecto.
FRASES = [
    "Explicame qué es una lista por comprensión en Python.",
    "Revisá los logs del deploy y decime si hay errores.",
    "El pull request de ayer ya está mergeado en la rama principal.",
    "Necesito consultar el bucket de BigQuery antes de cerrar el sprint.",
    "Mirá el ticket del backlog, creo que está mal estimado.",
    "Hola, ¿me escuchás bien?",
    "¿Querés que le pase los tests antes de mergear?",
    "¿Y si en vez de tocar la caché arreglamos la consulta?",
]

# Los términos en inglés se cuentan aparte del WER porque son los que separan a
# unas voces de otras: una voz que lee "Python" como si fuera castellano hunde
# justo las palabras que más importan en una conversación de programación.
TERMINOS_INGLES = [
    "Python",
    "logs",
    "deploy",
    "pull request",
    "mergeado",
    "bucket",
    "BigQuery",
    "sprint",
    "ticket",
    "backlog",
    "tests",
    "mergear",
]


def _ingles_en(frase: str) -> list[str]:
    """Qué términos en inglés contiene una frase."""
    dicho = normalize(frase)
    return [t for t in TERMINOS_INGLES if normalize(t) in dicho]


def _ingles_perdido(frase: str, entendido: str) -> list[str]:
    """De los términos en inglés de la frase, los que no sobrevivieron."""
    devuelto = normalize(entendido)
    return [t for t in _ingles_en(frase) if normalize(t) not in devuelto]


@dataclass
class VoiceResult:
    """Lo que salió de medir un motor con una voz."""

    engine: str
    voice: str
    speaker: int = 0
    wer: float = 0.0
    phrases: int = 0
    audio_s: float = 0.0
    elapsed_s: float = 0.0
    first_chunk_s: float = 0.0
    load_s: float = 0.0
    vram_mb: int = 0
    sample_path: str = ""
    question_sample_path: str = ""
    error: str | None = None
    samples: list[dict] = field(default_factory=list)
    english_total: int = 0
    english_ok: int = 0
    english_lost: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        nombre = Path(self.voice).stem if "/" in self.voice else self.voice
        if self.speaker:
            nombre = f"{nombre}#{self.speaker}"
        return f"{self.engine} · {nombre}"

    @property
    def english_ratio(self) -> float:
        """Proporción de términos en inglés que se entendieron."""
        return self.english_ok / self.english_total if self.english_total else 0.0

    @property
    def speed_ratio(self) -> float:
        return self.audio_s / self.elapsed_s if self.elapsed_s else 0.0


def run_voice(
    config: VoiceConfig,
    transcriber: Transcriber,
    *,
    phrases: list[str] | None = None,
    samples_dir: str | Path = "data/muestras",
) -> VoiceResult:
    """Mide un motor: lo hace hablar y comprueba si se le entiende.

    Args:
        config: Motor y voz a medir.
        transcriber: La caja 2 ya construida, que hace de oído.
        phrases: Qué decir. Por defecto, las de este módulo.
        samples_dir: Dónde dejar una muestra de audio para poder escucharla.
    """
    import time

    frases = phrases or FRASES
    resultado = VoiceResult(engine=config.engine, voice=config.voice, speaker=config.speaker)
    vram_antes = vram_used_mb()

    try:
        voz = Voice(config)
        inicio = time.monotonic()
        voz.warm_up()
        resultado.load_s = time.monotonic() - inicio
        resultado.vram_mb = max(0, vram_used_mb() - vram_antes)

        errores = 0.0
        for indice, frase in enumerate(frases):
            habla = asyncio.run(voz.say(frase))
            devuelto = asyncio.run(transcriber.transcribe(habla.audio))
            medida = word_error_rate(frase, devuelto.text)

            perdidos = _ingles_perdido(frase, devuelto.text)
            resultado.english_total += len(_ingles_en(frase))
            resultado.english_ok += len(_ingles_en(frase)) - len(perdidos)
            resultado.english_lost.extend(perdidos)

            errores += medida.wer
            resultado.phrases += 1
            resultado.audio_s += habla.duration_s
            resultado.elapsed_s += habla.elapsed_s
            resultado.first_chunk_s += habla.first_chunk_s
            resultado.samples.append(
                {
                    "dicho": frase,
                    "entendido": devuelto.text,
                    "wer": round(medida.wer, 4),
                    "primer_audio_s": round(habla.first_chunk_s, 3),
                    "ingles_perdido": perdidos,
                }
            )

            # Se guardan dos muestras por voz: una frase con extranjerismos, que
            # es donde se oye si pronuncia el inglés, y una pregunta, que es
            # donde se oye si levanta la entonación o la lee plana
            es_pregunta = "?" in frase
            if indice == 0 or (es_pregunta and not resultado.question_sample_path):
                destino = Path(samples_dir)
                destino.mkdir(parents=True, exist_ok=True)
                sufijo = "-pregunta" if indice else ""
                locutor = f"-{config.speaker}" if config.speaker else ""
                fichero = destino / (
                    f"{config.engine}-{Path(config.voice).stem}{locutor}{sufijo}.{habla.format}"
                )
                fichero.write_bytes(habla.audio)
                if indice == 0:
                    resultado.sample_path = str(fichero)
                else:
                    resultado.question_sample_path = str(fichero)

        if resultado.phrases:
            resultado.wer = errores / resultado.phrases
            resultado.first_chunk_s /= resultado.phrases
    except Exception as exc:  # noqa: BLE001 - un motor roto no corta el barrido
        resultado.error = f"{type(exc).__name__}: {exc}"

    return resultado


def pick_winner(
    results: list[VoiceResult], max_wer: float = 0.05
) -> tuple[VoiceResult | None, str]:
    """Descartar lo que no se entienda y, de lo que quede, el que antes suene.

    A igualdad de espera, el que menos VRAM ocupe.
    """
    validos = [r for r in results if r.error is None and r.phrases > 0]
    if not validos:
        return None, "Ningún motor llegó a ejecutarse."

    aptos = [r for r in validos if r.wer <= max_wer]
    if not aptos:
        mejor = min(validos, key=lambda r: r.wer)
        return None, (
            f"Ninguno bajó del {max_wer:.0%} de WER de vuelta. El más inteligible fue "
            f"{mejor.label} con {mejor.wer:.1%}."
        )

    ganador = min(aptos, key=lambda r: (round(r.first_chunk_s, 2), r.vram_mb))
    return ganador, (
        f"{ganador.label}: {ganador.wer:.1%} de WER de vuelta y {ganador.first_chunk_s:.2f}s "
        f"hasta el primer audio. Es el más rápido en empezar de los {len(aptos)} que se "
        f"entienden; {len(validos) - len(aptos)} quedaron fuera."
    )


def save(results: list[VoiceResult], path: str | Path) -> Path:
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


def load(path: str | Path) -> list[VoiceResult]:
    crudo = json.loads(Path(path).read_text(encoding="utf-8"))
    return [VoiceResult(**r) for r in crudo.get("resultados", [])]


def default_transcriber() -> Transcriber:
    """La caja 2 con la configuración elegida, que hace de oído del benchmark."""
    return Transcriber(TranscriberConfig.load("config/transcriber.toml"))
