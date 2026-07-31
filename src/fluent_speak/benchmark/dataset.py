"""Muestras de audio con su transcripción real.

Sin transcripción de referencia no se puede medir fidelidad, solo mirar el
resultado a ojo. El corpus por defecto es SLR61 de OpenSLR: español rioplatense
grabado por personas, con su texto exacto.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    """Un audio y lo que realmente se dijo en él."""

    audio_path: Path
    reference: str

    @property
    def id(self) -> str:
        return self.audio_path.stem


def load_openslr(
    audio_dir: str | Path,
    index_path: str | Path,
    limit: int | None = None,
    seed: int = 7,
) -> list[Sample]:
    """Carga muestras del formato de OpenSLR: un TSV de id y texto, y WAVs sueltos.

    Args:
        audio_dir: Carpeta con los .wav.
        index_path: TSV de dos columnas, identificador y transcripción.
        limit: Cuántas devolver. None son todas.
        seed: Semilla del muestreo, para que el benchmark sea repetible.

    Returns:
        Las muestras cuyo audio existe de verdad.
    """
    carpeta = Path(audio_dir)
    muestras: list[Sample] = []

    for linea in Path(index_path).read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        partes = linea.split("\t")
        if len(partes) < 2:
            continue
        identificador, texto = partes[0].strip(), partes[1].strip()
        wav = carpeta / f"{identificador}.wav"
        if wav.is_file():
            muestras.append(Sample(wav, texto))

    if limit is not None and len(muestras) > limit:
        # Muestreo fijo: la misma semilla da el mismo subconjunto, para poder
        # comparar ejecuciones entre sí
        muestras = random.Random(seed).sample(muestras, limit)

    return muestras


def total_duration_s(samples: list[Sample]) -> float:
    """Segundos de audio que suman las muestras."""
    import wave

    total = 0.0
    for muestra in samples:
        try:
            with wave.open(str(muestra.audio_path)) as w:
                total += w.getnframes() / w.getframerate()
        except (OSError, wave.Error):
            continue
    return total
