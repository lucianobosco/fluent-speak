"""Configuración de la caja 3. Propia, para poder usarla suelta."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class VoiceConfig:
    """Qué motor, qué voz y a qué velocidad.

    Attributes:
        engine: "piper" (local, rápido), "edge" (red) o "xtts" (clona una voz).
        voice: Qué significa depende del motor. En Piper y XTTS es una ruta a
            fichero; en edge, un nombre de catálogo como "es-AR-TomasNeural".
        speed: 1.0 es la velocidad natural de la voz.
        device: Solo para XTTS: "auto", "cuda" o "cpu".
        language: Necesario en los motores multilingües.
    """

    engine: str = "piper"
    voice: str = ""
    speed: float = 1.0
    device: str = "auto"
    language: str = "es"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> VoiceConfig:
        """Construye ignorando claves desconocidas, para no romper con TOML viejos."""
        conocidas = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in conocidas})

    @classmethod
    def load(cls, path: str | Path) -> VoiceConfig:
        """Lee un TOML con una sección [voice], o su raíz."""
        destino = Path(path)
        if not destino.is_file():
            return cls()
        with destino.open("rb") as fh:
            crudo = tomllib.load(fh)
        return cls.from_dict(crudo.get("voice", crudo))
