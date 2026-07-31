"""Carga de configuración desde config/settings.toml.

El fichero TOML es la fuente de verdad para los defaults de la app. Las API keys
pueden venir del entorno (OPENAI_API_KEY / GROQ_API_KEY) para no guardarlas en disco.

Uso:
    from fluent_speak.kernel.settings import load_settings

    settings = load_settings()          # autodetecta el fichero
    settings = load_settings("otro.toml")

Orden de búsqueda cuando no se pasa ruta explícita:
    1. $FLUENT_SPEAK_SETTINGS
    2. ./config/settings.toml (directorio de trabajo — es el caso del contenedor)
    3. config/settings.toml junto al repo (instalaciones editables, `pip install -e .`)
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

SETTINGS_ENV_VAR = "FLUENT_SPEAK_SETTINGS"
# Perfil recomendado al que vuelve «Restablecer». Se versiona en el repo; el
# fichero de trabajo (settings.toml) lo sobrescribe la propia interfaz.
PERFIL_RECOMENDADO = "settings.default.toml"
_RELATIVE_SETTINGS_PATH = Path("config") / "settings.toml"

# Raíz del repo: .../src/fluent_speak/kernel/settings.py -> subir 4 niveles.
# Solo es correcta en instalaciones editables; para el resto está resolve_settings_path().
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS_PATH = _PROJECT_ROOT / _RELATIVE_SETTINGS_PATH


def resolve_settings_path() -> Path:
    """Localiza el fichero de configuración a usar.

    Devuelve el primer candidato que exista, o el del repo como último recurso
    (load_settings ya sabe caer a los defaults si no está).
    """
    candidates = []

    from_env = os.getenv(SETTINGS_ENV_VAR)
    if from_env:
        candidates.append(Path(from_env))

    candidates.append(Path.cwd() / _RELATIVE_SETTINGS_PATH)
    candidates.append(DEFAULT_SETTINGS_PATH)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return DEFAULT_SETTINGS_PATH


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
    initial_prompt: str = ""  # vocabulario del dominio, orienta la transcripción


@dataclass
class TTSSettings:
    provider: str = "edge_tts"
    voice: str = "es-ES-AlvaroNeural"
    device: str = "auto"  # "auto", "cuda", "cpu". Solo aplica a los TTS locales
    speed: float = 1.0


@dataclass
class VADSettings:
    provider: str = "webrtcvad"
    silence_threshold_ms: int = 1500
    sensitivity: int = 2  # 0 (leniente) a 3 (estricto)
    input_gain: float = 1.0  # multiplicador de volumen del micrófono
    device_index: int | None = None  # micrófono a usar; None = el del sistema


@dataclass
class SpeakerSettings:
    """Verificación de locutor: solo atender a la voz del dueño.

    Sin esto, el ruido que el VAD toma por voz llega al STT y Whisper alucina
    muletillas ("Gracias.", "Y ya está.") que se cuelan en la conversación.
    """

    enabled: bool = True
    model_path: str = "/models/speaker/spk_resnet34.onnx"
    reference_path: str = "/models/speaker/voz_referencia.npy"
    threshold: float = 0.50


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
    speaker: SpeakerSettings = field(default_factory=SpeakerSettings)
    keyboard: KeyboardSettings = field(default_factory=KeyboardSettings)

    def to_dict(self) -> dict:
        return asdict(self)


def load_settings(path: str | Path | None = None) -> Settings:
    """Lee la configuración desde un TOML, cayendo a los defaults si no existe.

    Args:
        path: Ruta al fichero TOML. None = autodetectar (ver `resolve_settings_path`).

    Returns:
        Settings con los valores del fichero mezclados sobre los defaults.
    """
    settings_path = Path(path) if path is not None else resolve_settings_path()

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
        speaker=_build(SpeakerSettings, raw.get("speaker", {})),
        keyboard=_build(KeyboardSettings, raw.get("keyboard", {})),
    )

    _apply_env_overrides(settings)
    return settings


def _apply_env_overrides(settings: Settings) -> None:
    """Aplica las variables de entorno sobre lo leído del fichero.

    Precedencia estándar: entorno > fichero > defaults. Es lo que permite
    apuntar el contenedor a `http://ollama:11434` o inyectar credenciales sin
    tocar el TOML ni guardarlas en disco.
    """
    api_key_var = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}.get(settings.llm.provider)
    if api_key_var:
        settings.llm.api_key = os.getenv(api_key_var) or settings.llm.api_key

    settings.llm.host = os.getenv("OLLAMA_HOST") or settings.llm.host


def load_recommended(path: str | Path | None = None) -> Settings:
    """Configuración recomendada de fábrica.

    Si no está el fichero de referencia, caen los defaults de los dataclasses,
    que son más conservadores (sin GPU) pero funcionan en cualquier máquina.
    """
    origen = (
        Path(path) if path is not None else resolve_settings_path().with_name(PERFIL_RECOMENDADO)
    )
    if not origen.is_file():
        logger.warning(f"Sin perfil recomendado en {origen}; se usan los defaults")
        return Settings()
    return load_settings(origen)


def save_settings(settings: Settings, path: str | Path | None = None) -> Path:
    """Escribe la configuración a disco, para que sobreviva al recargar.

    No se usa una librería: el esquema es nuestro y solo tiene cadenas, números
    y booleanos, así que un serializador de veinte líneas evita una dependencia.

    Returns:
        La ruta donde se escribió.
    """
    destino = Path(path) if path is not None else resolve_settings_path()
    destino.parent.mkdir(parents=True, exist_ok=True)

    lineas: list[str] = [
        "# Generado desde la interfaz. Se puede editar a mano igualmente.",
    ]
    for seccion, valores in settings.to_dict().items():
        lineas.append(f"\n[{seccion}]")
        for clave, valor in valores.items():
            if valor is None:
                # Sin valor: se deja comentado para que se vea que existe
                lineas.append(f"# {clave} =")
            else:
                lineas.append(f"{clave} = {_toml(valor)}")

    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    logger.info(f"Configuración guardada en {destino}")
    return destino


def _toml(valor: object) -> str:
    """Serializa un escalar al formato TOML."""
    if isinstance(valor, bool):
        return "true" if valor else "false"
    if isinstance(valor, (int, float)):
        return str(valor)
    texto = str(valor).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{texto}"'


def _build(cls: type, values: dict) -> object:
    """Instancia un dataclass ignorando claves desconocidas del TOML."""
    known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    unknown = set(values) - known
    if unknown:
        logger.warning(f"Claves ignoradas en [{cls.__name__}]: {sorted(unknown)}")
    return cls(**{k: v for k, v in values.items() if k in known})
