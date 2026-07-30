"""Carga de configuración desde config/settings.toml.

El fichero TOML es la fuente de verdad para los defaults de la app. Las API keys
pueden venir del entorno (OPENAI_API_KEY / GROQ_API_KEY) para no guardarlas en disco.

Uso:
    from fluent_speak.kernel.settings import load_settings

    settings = load_settings()          # busca config/settings.toml en la raíz
    settings = load_settings("otro.toml")
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

# Raíz del repo: .../src/fluent_speak/kernel/settings.py -> subir 4 niveles
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS_PATH = _PROJECT_ROOT / "config" / "settings.toml"


@dataclass
class LLMSettings:
    provider: str = "ollama"
    model: str = "llama3.1"
    api_key: str = ""
    host: str = "http://localhost:11434"  # solo para ollama


@dataclass
class STTSettings:
    provider: str = "faster_whisper"
    model: str = "base"
    language: str | None = "es"
    device: str = "auto"
    compute_type: str = "auto"


@dataclass
class TTSSettings:
    provider: str = "edge_tts"
    voice: str = "es-ES-AlvaroNeural"


@dataclass
class VADSettings:
    provider: str = "webrtcvad"
    silence_threshold_ms: int = 1500
    sensitivity: int = 2  # 0 (leniente) a 3 (estricto)


@dataclass
class KeyboardSettings:
    toggle_key: str = "f9"


@dataclass
class Settings:
    """Configuración completa de la aplicación."""

    llm: LLMSettings = field(default_factory=LLMSettings)
    stt: STTSettings = field(default_factory=STTSettings)
    tts: TTSSettings = field(default_factory=TTSSettings)
    vad: VADSettings = field(default_factory=VADSettings)
    keyboard: KeyboardSettings = field(default_factory=KeyboardSettings)

    def to_dict(self) -> dict:
        return asdict(self)


def load_settings(path: str | Path | None = None) -> Settings:
    """Lee la configuración desde un TOML, cayendo a los defaults si no existe.

    Args:
        path: Ruta al fichero TOML. None = config/settings.toml en la raíz del repo.

    Returns:
        Settings con los valores del fichero mezclados sobre los defaults.
    """
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH

    raw: dict = {}
    if settings_path.is_file():
        with settings_path.open("rb") as fh:
            raw = tomllib.load(fh)
        logger.info(f"Settings cargados desde {settings_path}")
    else:
        logger.warning(f"No se encontró {settings_path}; usando valores por defecto")

    vad_raw = dict(raw.get("vad", {}))
    # "silence_level" es el nombre legacy de la sensibilidad en settings.toml
    if "sensitivity" not in vad_raw and "silence_level" in vad_raw:
        vad_raw["sensitivity"] = vad_raw.pop("silence_level")
    vad_raw.pop("silence_level", None)

    settings = Settings(
        llm=_build(LLMSettings, raw.get("llm", {})),
        stt=_build(STTSettings, raw.get("stt", {})),
        tts=_build(TTSSettings, raw.get("tts", {})),
        vad=_build(VADSettings, vad_raw),
        keyboard=_build(KeyboardSettings, raw.get("keyboard", {})),
    )

    # Las API keys vacías se completan desde el entorno
    if not settings.llm.api_key:
        env_var = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}.get(settings.llm.provider)
        if env_var:
            settings.llm.api_key = os.getenv(env_var, "")

    return settings


def _build(cls: type, values: dict) -> object:
    """Instancia un dataclass ignorando claves desconocidas del TOML."""
    known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    unknown = set(values) - known
    if unknown:
        logger.warning(f"Claves ignoradas en [{cls.__name__}]: {sorted(unknown)}")
    return cls(**{k: v for k, v in values.items() if k in known})
