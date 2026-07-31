"""Lo que devuelve la caja 3."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Speech:
    """Audio sintetizado y lo que costó producirlo.

    Attributes:
        audio: Los bytes, en el formato que diga `format`.
        format: "wav" o "mp3". Hay que mirarlo antes de reproducir: no todos los
            motores devuelven lo mismo.
        sample_rate: Frecuencia del audio generado.
        first_chunk_s: Cuánto tardó en salir el primer trozo. Es lo que se nota
            al conversar: si el motor entrega mientras sintetiza, se puede
            empezar a reproducir antes de que termine.
        elapsed_s: Total hasta tener todo el audio.
    """

    audio: bytes
    format: str = "wav"
    sample_rate: int = 22050
    first_chunk_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def duration_s(self) -> float:
        """Segundos de audio generados. Cero si no se puede saber sin decodificar."""
        from fluent_speak.transcriber.audio import duration_of_encoded

        return duration_of_encoded(self.audio)

    @property
    def speed_ratio(self) -> float:
        """Veces más rápido que tiempo real. Por debajo de 1 no sirve para hablar."""
        duracion = self.duration_s
        return duracion / self.elapsed_s if self.elapsed_s and duracion else 0.0

    @property
    def empty(self) -> bool:
        return not self.audio
