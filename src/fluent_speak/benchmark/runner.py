"""Ejecuta el benchmark: cada combinación contra las mismas muestras.

Una combinación a la vez y liberando la GPU entre medias: si conviven dos
modelos en memoria, los tiempos dejan de ser comparables.
"""

from __future__ import annotations

import gc
import json
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from fluent_speak.benchmark.dataset import Sample
from fluent_speak.benchmark.wer import word_error_rate
from fluent_speak.transcriber import Transcriber, TranscriberConfig


@dataclass(frozen=True)
class Combo:
    """Una configuración a medir."""

    model: str
    device: str
    compute_type: str

    @property
    def label(self) -> str:
        return f"{self.model} · {self.device} · {self.compute_type}"


@dataclass
class ComboResult:
    """Lo que salió de medir una combinación."""

    model: str
    device: str
    compute_type: str
    wer: float = 0.0
    samples: int = 0
    audio_s: float = 0.0
    elapsed_s: float = 0.0
    load_s: float = 0.0
    vram_mb: int = 0
    error: str | None = None
    transcriptions: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.model} · {self.device} · {self.compute_type}"

    @property
    def speed_ratio(self) -> float:
        """Veces más rápido que tiempo real. Por debajo de 1 no sirve para hablar."""
        return self.audio_s / self.elapsed_s if self.elapsed_s else 0.0

    @property
    def s_per_audio_s(self) -> float:
        """Segundos de proceso por segundo de audio. Menos es mejor."""
        return self.elapsed_s / self.audio_s if self.audio_s else 0.0


def vram_used_mb() -> int:
    """VRAM ocupada ahora mismo, en MB. Cero si no hay GPU o nvidia-smi."""
    try:
        salida = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return int(salida.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 - sin GPU o sin nvidia-smi, se informa cero
        return 0


def run_combo(
    combo: Combo,
    samples: list[Sample],
    *,
    language: str | None = "es",
    initial_prompt: str = "",
    on_progress: Callable[[int, int], None] | None = None,
) -> ComboResult:
    """Mide una combinación sobre todas las muestras.

    El modelo se carga aparte del bucle para que su coste no se mezcle con el de
    transcribir, y la primera muestra se descarta como calentamiento.
    """
    import asyncio

    resultado = ComboResult(combo.model, combo.device, combo.compute_type)
    vram_antes = vram_used_mb()

    config = TranscriberConfig(
        model=combo.model,
        device=combo.device,
        compute_type=combo.compute_type,
        language=language,
        initial_prompt=initial_prompt,
    )
    transcriptor = Transcriber(config)

    try:
        inicio_carga = time.monotonic()
        transcriptor.warm_up()
        resultado.load_s = time.monotonic() - inicio_carga
        resultado.vram_mb = max(0, vram_used_mb() - vram_antes)

        errores_total = 0.0
        for indice, muestra in enumerate(samples, start=1):
            audio = muestra.audio_path.read_bytes()
            transcripcion = asyncio.run(transcriptor.transcribe(audio))

            medida = word_error_rate(muestra.reference, transcripcion.text)
            errores_total += medida.wer
            resultado.samples += 1
            resultado.elapsed_s += transcripcion.elapsed_s
            resultado.audio_s += _duracion_wav(muestra.audio_path)
            resultado.transcriptions.append(
                {
                    "id": muestra.id,
                    "referencia": muestra.reference,
                    "transcrito": transcripcion.text,
                    "wer": round(medida.wer, 4),
                }
            )
            if on_progress is not None:
                on_progress(indice, len(samples))

        resultado.wer = errores_total / resultado.samples if resultado.samples else 1.0
    except Exception as exc:  # noqa: BLE001 - una combinación rota no corta el barrido
        resultado.error = f"{type(exc).__name__}: {exc}"
    finally:
        # Soltar la GPU antes de la siguiente combinación
        del transcriptor
        gc.collect()

    return resultado


def run_all(
    combos: Iterable[Combo],
    samples: list[Sample],
    *,
    language: str | None = "es",
    initial_prompt: str = "",
    on_combo: Callable[[Combo, ComboResult], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[ComboResult]:
    """Recorre todas las combinaciones, de una en una."""
    resultados = []
    for combo in combos:
        resultado = run_combo(
            combo,
            samples,
            language=language,
            initial_prompt=initial_prompt,
            on_progress=on_progress,
        )
        resultados.append(resultado)
        if on_combo is not None:
            on_combo(combo, resultado)
    return resultados


def save(results: list[ComboResult], path: str | Path) -> Path:
    """Guarda los resultados en JSON, con fecha."""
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


def load(path: str | Path) -> list[ComboResult]:
    """Lee resultados guardados."""
    crudo = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ComboResult(**r) for r in crudo.get("resultados", [])]


def pick_winner(
    results: list[ComboResult], max_wer: float = 0.10
) -> tuple[ComboResult | None, str]:
    """Aplica la regla: descartar por encima del techo de error, y de los que
    queden, el más rápido.

    Returns:
        El ganador y una explicación. Si nadie baja del techo, ganador None: es
        mejor decirlo que elegir el menos malo.
    """
    validos = [r for r in results if r.error is None and r.samples > 0]
    if not validos:
        return None, "Ninguna combinación llegó a ejecutarse."

    aptos = [r for r in validos if r.wer <= max_wer]
    if not aptos:
        mejor = min(validos, key=lambda r: r.wer)
        return None, (
            f"Ninguna bajó del {max_wer:.0%} de WER. La más fiel fue "
            f"{mejor.label} con {mejor.wer:.1%}."
        )

    ganador = min(aptos, key=lambda r: r.s_per_audio_s)
    descartados = len(validos) - len(aptos)
    return ganador, (
        f"{ganador.label}: {ganador.wer:.1%} de WER y {ganador.speed_ratio:.1f}× "
        f"tiempo real. Es la más rápida de las {len(aptos)} que bajan del "
        f"{max_wer:.0%}; {descartados} quedaron fuera por error alto."
    )


def _duracion_wav(path: Path) -> float:
    import wave

    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except (OSError, wave.Error):
        return 0.0
