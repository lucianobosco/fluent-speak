"""Configuración del transcriptor. Propia, para poder usarlo suelto."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class TranscriberConfig:
    """Qué modelo usar y cómo.

    Attributes:
        model: "tiny", "base", "small", "medium", "large-v3", "large-v3-turbo".
        device: "auto", "cuda" o "cpu".
        compute_type: "auto", "float16" en GPU, "int8" en CPU (el doble de rápido).
        language: Idioma forzado. None para detectarlo.
        initial_prompt: Vocabulario del dominio. Sin esto "Python" sale "país".
        vad_filter: VAD interno del modelo, recorta lo que no sea voz.
        condition_on_previous_text: Encadena el contexto entre segmentos. En
            falso a propósito: si el modelo alucina, así no se realimenta.
        no_speech_threshold: Descarta segmentos que el modelo cree que no son habla.
        beam_size: Más ancho transcribe algo mejor y tarda algo más.
    """

    model: str = "large-v3-turbo"
    device: str = "auto"
    compute_type: str = "auto"
    language: str | None = "es"
    initial_prompt: str = ""
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    beam_size: int = 5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> TranscriberConfig:
        """Construye ignorando claves desconocidas, para no romper con TOML viejos."""
        conocidas = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in conocidas})

    @classmethod
    def load(cls, path: str | Path) -> TranscriberConfig:
        """Lee un TOML con una sección [transcriber], o su raíz."""
        destino = Path(path)
        if not destino.is_file():
            return cls()
        with destino.open("rb") as fh:
            crudo = tomllib.load(fh)
        return cls.from_dict(crudo.get("transcriber", crudo))
