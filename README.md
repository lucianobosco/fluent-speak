# fluent-speak

**Programa con la voz** — asistente de programación conversacional basado en voz (STT → LLM → TTS).

## Resumen del proyecto

`fluent-speak` es un framework Python para crear asistentes de programación interactivos por voz. La arquitectura sigue los principios de **Clean Architecture** y **DDD** (Domain-Driven Design), separando el dominio (conversaciones, mensajes) de los adapters externos (LLM providers, STT/TTS engines, VAD).

### Características principales

- **Arquitectura hexagonal (ports & adapters)**: Fácil cambio de proveedores STT, TTS y LLM sin modificar el núcleo del dominio
- **Detección de actividad de voz**: Adapter WebRTC VAD para detectar inicio y fin del habla
- **Activación con tecla global**: prevista (F9 / Ctrl+Space), todavía sin implementar
- **UI con Streamlit**: Interfaz web interactiva para monitorear y controlar la conversación
- **Standalone + compatible con Cline**: Diseñado para funcionar como aplicación independiente pero preparado para integrarse con Cline durante el desarrollo

### Flujo de la conversación

```
[Iniciar conversación] → [Grabas en el navegador] → [Detienes la grabación]
                                            ↓
                                    [STT transcribe]
                                            ↓
                                    [LLM genera respuesta]
                                            ↓
                                    [TTS sintetiza voz]
                                            ↓
                              [Audio reproducido automáticamente]
```

## Instalación

### Requisitos previos

- Python 3.11 o superior
- Acceso a micrófono
- (Opcional) Cuenta con OpenAI, Ollama o Groq para el LLM

### Instalación del proyecto

**Siempre usa un entorno virtual para no contaminar el host:**

```bash
cd fluent-speak
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Dependencias opcionales por proveedor

| Proveedor | Instalación adicional | Nota |
|-----------|----------------------|------|
| **OpenAI** | `openai>=1.0` | Incluido en dependencies |
| **Ollama** | `ollama` + servidor local | Descargar desde [ollama.com](https://ollama.com) |
| **Groq** | `groq` | Requiere API key de Groq |
| **faster-whisper** | `faster-whisper`, `torch`, `torchaudio` | Modelo se descarga automáticamente |
| **edge-tts** | `edge-tts` | TTS gratuito de Microsoft |
| **Coqui-TTS** | `coqui-tts` | TTS local, más pesado |

## Configuración

### Archivo de configuración

`config/settings.toml` es la fuente de verdad de los valores por defecto. Lo lee
`kernel/settings.py`: si el fichero no existe se usan los defaults, las claves
desconocidas se ignoran con un aviso, y una `api_key` vacía se completa desde
`OPENAI_API_KEY` / `GROQ_API_KEY` según el proveedor.

```toml
[llm]
provider = "ollama"       # "openai", "ollama", "groq"
model = "llama3.1"
api_key = ""              # Vacío = se lee de OPENAI_API_KEY / GROQ_API_KEY
host = "http://localhost:11434"   # Solo para ollama

[stt]
provider = "faster_whisper"
model = "base"            # "tiny", "base", "small", "medium", "large-v3"
language = "es"
device = "auto"           # "auto", "cpu", "cuda"
compute_type = "auto"

[tts]
provider = "edge_tts"     # "edge_tts", "coqui_tts"
voice = "es-ES-AlvaroNeural"

[vad]
provider = "webrtcvad"
silence_threshold_ms = 1500   # ms de silencio antes de cerrar el turno
sensitivity = 2               # 0 (leniente) a 3 (estricto)

[keyboard]
toggle_key = "f9"         # Reservado: la tecla global aún no está implementada
```

Para ver la configuración resuelta: `fluent-speak config`.

## Uso

### Iniciar la aplicación

```bash
fluent-speak ui            # lanza la interfaz Streamlit
fluent-speak config        # muestra la configuración efectiva
fluent-speak devices       # lista los micrófonos disponibles
fluent-speak models        # lista los modelos del proveedor LLM configurado

# Equivalente a `fluent-speak ui`:
streamlit run src/fluent_speak/adapters/streamlit_components/app.py
```

### Controles

| Acción | Control |
|--------|---------|
| Iniciar conversación | Botón **Iniciar conversación** |
| Grabar un mensaje | Grabador del navegador (`st.audio_input`) |
| Detener conversación | Botón **Detener conversación** |
| Configurar proveedores | Panel lateral en Streamlit |

> La activación con tecla global (F9 / Ctrl+Space) todavía no está implementada; ver
> [Limitaciones actuales](#limitaciones-actuales).

### Flujo de interacción

1. Pulsa **Iniciar conversación**
2. Graba tu mensaje desde el navegador y detén la grabación
3. El audio se transcribe con STT y se envía al LLM
4. El LLM genera una respuesta que se sintetiza en voz y se reproduce sola
5. Pulsa **Detener conversación** para terminar

## Arquitectura del sistema

### Diagrama de arquitectura hexagonal

```
                    ┌─────────────────────────────┐
                    │   application/              │ ← Composition Root + DI
                    │   kernel/                   │
                    ├─────────────────────────────┤
                    │   adapters/                 │ ← CLI, Streamlit UI
                    │   infrastructure/           │ ← Implements ports
                    ├─────────────────────────────┤
         ←──────────│   domain/port/              │ ← Interfaces (Protocolos)
      Audio Out     │   service/                  │
      API Requests → │   model/                    │ ← Core del dominio
      User Input →   └─────────────────────────────┘
                       ↑
                       │  Dependencias apuntan HACIA adentro
```

### Principio de inversión de dependencias

```
      Las dependencias apuntan HACIA adentro
      
      ┌─────────────────────────────┐
      │   infrastructure/           │ ← implements ports (conoce el dominio)
      │   adapters/                 │ ← usa infrastructure + domain
      │   application/              │
      ├─────────────────────────────┤
      │   kernel/                   │
      │   shared/                   │
      ├─────────────────────────────┤
      │   domain/                   │ ← NO imports desde fuera
      └─────────────────────────────┘
```

**Regla principal:** Las dependencias siempre apuntan hacia el dominio. La capa de infrastructure *implementa* los ports del dominio, nunca al revés. Esto permite cambiar un proveedor LLM o motor STT sin tocar la lógica de dominio.

### Cambiar proveedores fácilmente

Gracias a la arquitectura hexagonal, cambiar un proveedor es tan simple como:

1. Crear un nuevo adapter que implemente el port correspondiente
2. Inyectarlo en el composition root

```python
# infrastructure/llm/openai_llm.py — nuevo provider
from fluent_speak.domain.port.llm_port import LLMProvider

class OpenAILLM(LLMProvider):
    async def generate(self, messages, model, temperature=0.1, max_tokens=8192) -> str:
        # Implementación con OpenAI API
        ...

# En el composition root (application/providers.py):
llm_provider: LLMProvider = OpenAILLM(OpenAIConfig(api_key="sk-..."))
```

## Capas del proyecto

### `domain/` — Core del dominio (estable)

La capa más interna contiene toda la lógica de negocio y las interfaces (ports).

#### Modelos (`model/`)

**`Message`**
Representa un mensaje individual en una conversación.

```python
@dataclass(frozen=False)
class Message:
    role: str                    # "system", "user", "assistant"
    content: str
    timestamp: datetime
    
    @property
    def is_user(self) -> bool           # ¿es del usuario?
    def to_dict(self) -> dict            # serialización para LLM
    
    @classmethod
    def system(cls, content: str)        # factory: mensaje de sistema
    @classmethod
    def user(cls, content: str)          # factory: mensaje del usuario
    @classmethod
    def assistant(cls, content: str)     # factory: mensaje del asistente
```

**`Conversation`**
Contenedor de mensajes con estado y configuración de voz.

```python
@dataclass(frozen=False)
class Conversation:
    id: str                        # identificador único (hex 8 chars)
    messages: list[Message]        # historial de mensajes
    status: ConversationStatus     # idle | recording | processing | speaking
    created_at: datetime
    is_active: bool
    voice_settings: VoiceSettings
    
    def add_message(message: Message) -> None
    @property message_count(self) -> int
    @property last_user_message(self) -> Message | None
    def start(self) -> None         # inicia la conversación
    def stop(self) -> None          # detiene la conversación
    def to_dict(self) -> dict       # serialización completa
```

**`ConversationStatus`** (Enum)
| Valor | Descripción |
|-------|-------------|
| `IDLE` | Inactivo, esperando interacción |
| `RECORDING` | Grabando audio del micrófono |
| `PROCESSING` | Procesando con el LLM |
| `SPEAKING` | Reproduciendo respuesta por TTS |

**`VoiceSettings`**
Configuración de voz para una conversación.

```python
@dataclass
class VoiceSettings:
    language: str = "es"              # idioma (default: español)
    speed: float = 1.0               # velocidad de reproducción
    speaker_wav: str | None = None   # archivo WAV personalizado
```

#### Ports (`port/`) — Interfaces del sistema

Los ports definen las interfaces que los adapters externos deben implementar. El core del sistema habla solo con estos protocolos, nunca con implementaciones concretas.

**`LLMProvider`** (`llm_port.py`)
Interfaz para proveedores de LLM (OpenAI, Ollama, Groq, etc.).

```python
class LLMProvider(Protocol):
    async def generate(
        self,
        messages: Sequence[Message],   # historial completo
        model: str,                     # identificador del modelo
        temperature: float = 0.1,       # creatividad (0=preciso, 1=creativo)
        max_tokens: int = 8192,        # tokens máximos en respuesta
    ) -> str:                           # texto generado
    
    async def generate_stream(
        self,
        messages: Sequence[Message],
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[str]:            # fragmentos de texto
    
    async def list_available_models(self) -> list[str]:
        # devuelve los modelos disponibles en el proveedor
```

**`SpeechToTextProvider`** (`stt_port.py`)
Interfaz para motores STT (faster-whisper, etc.).

```python
@dataclass
class Transcript:
    text: str
    timings: list[dict] | None = None
    language: str | None = None


class SpeechToTextProvider(Protocol):
    async def transcribe(
        self,
        audio_data: bytes,          # PCM crudo (16kHz, mono) o fichero ya codificado
        sample_rate: int = 16000,
        language: str | None = None,  # None = autodetectar
        **kwargs,
    ) -> Transcript:
        ...
```

**`TextToSpeechProvider`** (`tts_port.py`)
Interfaz para motores TTS (Coqui-TTS, edge-tts, etc.).

```python
@dataclass
class SynthesisResult:
    audio_data: bytes
    format: str = "wav"        # edge-tts devuelve "mp3", Coqui "wav"
    sample_rate: int = 24000
    duration: float | None = None


class TextToSpeechProvider(Protocol):
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,   # None = voz por defecto del provider
        speed: float = 1.0,
        **kwargs,
    ) -> SynthesisResult:
        ...
```

> Comprueba siempre `SynthesisResult.format` antes de reproducir: no todos los
> proveedores devuelven WAV.

**`VoiceActivityDetector`** (`vad_port.py`)
Interfaz para detectores de actividad de voz (webrtcvad, etc.).

```python
class VoiceActivityDetector(Protocol):
    async def listen(
        self,
        on_speech_start: Callable[[], None],      # callback al iniciar habla
        on_speech_end: Callable[[], None],         # callback al terminar habla
        silence_threshold_seconds: float = 1.5,   # umbral de silencio (s)
    ) -> None:
        """Escucha el micrófono y notifica eventos de voz."""
```

#### Services (`service/`) — Lógica de negocio orquestadora

**`ConversationService`**
Gestiona la lógica de negocio de las conversaciones. Conoce el dominio pero NO los adapters externos.

```python
@dataclass(frozen=False)
class ConversationService:
    def create_conversation(self, system_message: str | None = None) -> Conversation
        # Crea nueva conversación con optional system prompt
    
    def add_user_message(self, conversation: Conversation, text: str) -> Message
        # Agrega mensaje del usuario al historial
    
    def add_assistant_message(self, conversation: Conversation, text: str) -> Message
        # Agrega respuesta del asistente al historial
    
    def get_history_for_llm(self, conversation: Conversation) -> list[dict]
        # Devuelve historial formateado para enviar al LLM
        # Omite system prompts internos (los deja solo al inicio)
    
    def truncate_to_context_window(self, conversation: Conversation, max_messages: int = 20) -> None
        # Trunca el historial para evitar exceder ventana de contexto del LLM
        # Mantiene el system prompt y los últimos N mensajes
```

### `shared/` — Utilidades transversales

**`audio_utils.py`**
Funciones de utilidad para procesamiento de audio.

| Función | Descripción | Entrada | Salida |
|---------|-------------|---------|--------|
| `pcm_to_wav_bytes(pcm_data, sample_rate=16000, num_channels=1)` | Convierte PCM crudo (16-bit signed LE) a formato WAV en memoria | bytes (PCM) | bytes (WAV) |
| `split_audio_chunks(audio_data, chunk_size_samples=48000)` | Divide audio crudo en chunks para procesamiento incremental | bytes | Iterator[bytes] |
| `get_device_name_from_index(device_index)` | Obtiene el nombre del dispositivo de audio por índice | int | str \| None |

**`logger_config.py`**
Configuración centralizada de logging con loguru. Formato: `<time> | <level> | <module>:<func>:<line> - <message>`

```python
def get_logger(name: str) -> type[logger]  # logger bind para módulo
def configure_logging(level: str = "DEBUG") -> None  # configuración central
```

### `infrastructure/` — Adapters externos (capa de detalles)

Todos los adapters implementan los ports definidos en `domain/port/`. A continuación se detalla cada adapter disponible:

#### LLM Providers

**OpenAI** (`infrastructure/llm/openai_llm.py`)
- **Port**: `LLMProvider`
- **Modelo por defecto**: `gpt-4o`
- **Requisitos**: API key de OpenAI (se configura en `config/settings.toml`)
- **Métodos implementados**:
  - `generate(messages, model, temperature, max_tokens)` → `str`: Llamada completa a la API de OpenAI
  - `generate_stream(messages, model, temperature, max_tokens)` → `AsyncIterator[str]`: Streaming de tokens via `async_openai.chat.completions.create(stream=True)`
  - `list_available_models()` → `list[str]`: Lista modelos disponibles vía `openai.models.list()`

**Ollama** (`infrastructure/llm/ollama_llm.py`)
- **Port**: `LLMProvider`
- **Modelo por defecto**: `llama3.1`
- **Requisitos**: Servidor Ollama local corriendo (default: `http://localhost:11434`)
- **Métodos implementados**:
  - `generate(messages, model, temperature, max_tokens)` → `str`: POST a `/api/chat` con `stream=false`
  - `generate_stream(messages, model, temperature, max_tokens)` → `AsyncIterator[str]`: POST a `/api/chat` con `stream=true`, yield chunk por chunk
  - `list_available_models()` → `list[str]`: GET a `/api/tags`, extrae nombres de modelos locales

**Groq** (`infrastructure/llm/groq_llm.py`)
- **Port**: `LLMProvider`
- **Modelo por defecto**: `llama-3.3-70b-versatile`
- **Requisitos**: API key de Groq (default: `gsk_...`)
- **Métodos implementados**:
  - `generate(messages, model, temperature, max_tokens)` → `str`: POST a `https://api.groq.com/openai/v1/chat/completions`
  - `generate_stream(messages, model, temperature, max_tokens)` → `AsyncIterator[str]`: Streaming con `groq.ChatCompletion.create(stream=True)`
  - `list_available_models()` → `list[str]`: Lista modelos rápidos de Groq (Mixtral, llama, gemma, etc.)

#### STT Provider

**faster-whisper** (`infrastructure/stt/faster_whisper_stt.py`)
- **Port**: `SpeechToTextProvider`
- **Modelo por defecto**: `base` (también soporta: tiny, base, small, medium, large)
- **Requisitos**: `faster-whisper`, `torch`, `torchaudio` — modelo se descarga automáticamente la primera vez
- **Métodos implementados**:
  - `transcribe(audio_data, sample_rate, language)` → `Transcript`: acepta PCM crudo o
    un fichero ya codificado (WAV/Ogg/FLAC/MP3), ejecuta la inferencia fuera del event
    loop y devuelve texto + tiempos por segmento

#### TTS Providers

**edge-tts** (`infrastructure/tts/edge_tts_voice.py`)
- **Port**: `TextToSpeechProvider`
- **Voz por defecto**: `es-ES-AlvaroNeural` (español de España)
- **Requisitos**: `edge-tts` — servicio gratuito de Microsoft Edge
- **Métodos implementados**:
  - `synthesize(text, voice, speed)` → `SynthesisResult`: streaming de edge-tts a memoria,
    devuelve **MP3** (`format="mp3"`)
  - `list_available_voices()` → `list[str]`: Consulta voces disponibles vía `edge_tts.list_voices()`

**Coqui-TTS** (`infrastructure/tts/coqui_voice.py`)
- **Port**: `TextToSpeechProvider`
- **Modelo por defecto**: configurable (TTS model + voice checkpoint)
- **Requisitos**: `coqui-tts`, modelo TTS descargado previamente
- **Métodos implementados**:
  - `synthesize(text, voice, speed)` → `SynthesisResult`: inferencia de Coqui → WAV en memoria.
    Aquí `voice` es un **WAV de referencia** para clonar la voz, no un nombre de voz
  - `list_available_voices()` → `list[str]`: WAVs de referencia configurados

#### VAD Provider

**webrtcvad** (`infrastructure/vad/webrtc_vad.py`)
- **Port**: `VoiceActivityDetector`
- **Umbral por defecto**: `1.5` segundos de silencio
- **Requisitos**: `webrtcvad`, `pyaudio` — sin descarga de modelos
- **Métodos implementados**:
  - `listen(on_speech_start, on_speech_end, on_audio_chunk, silence_threshold_seconds)`:
    captura el micrófono en un hilo aparte (no bloquea el event loop) y notifica
    inicio/fin de habla. Los callbacks se ejecutan en ese hilo
  - `list_available_microphones()` → lista de dispositivos de entrada (índice, nombre, sample rate)
  - `stop()` → detiene la captura desde otro hilo; también sirve como context manager

> `infrastructure/audio/` está reservado para la captura de micrófono independiente
> del VAD; hoy la captura vive dentro del adapter WebRTC.

### `adapters/` — Interfaces de usuario

| Directorio | Responsabilidad | Estado |
|------------|----------------|--------|
| `cli/` | CLI del proyecto (entry point: `fluent-speak`) | ✅ `ui`, `config`, `devices`, `models` |
| `streamlit_components/` | UI conversacional con Streamlit | ✅ Implementado |

#### Streamlit UI (`adapters/streamlit_components/app.py`)

Interfaz web interactiva para controlar la conversación completa:

**Panel lateral (Configuración):**
- Selección de proveedor LLM (OpenAI / Ollama / Groq) con campos para modelo y API key
- Selección de proveedor STT (faster-whisper) con modelo
- Selección de proveedor TTS (edge-tts / Coqui-TTS) con voz
- Configuración VAD: sensibilidad (0-3) y umbral de silencio en ms
- Botón "Nueva conversación" para limpiar el historial

**Panel principal:**
- Header con ID de conversación único
- Historial de mensajes (el system prompt queda oculto)
- Estado actual: IDLE / RECORDING / PROCESSING / SPEAKING
- Botón principal "Iniciar/Detener conversación"
- Medidor de volumen del micrófono y grabador del navegador
- Panel expandible con info del historial

**Flujo de interacción en UI:**
1. Configurar providers en panel lateral
2. Click "Iniciar conversación"
3. Grabar el mensaje con el grabador del navegador y detenerlo
4. STT transcribe → LLM genera respuesta → TTS sintetiza y se reproduce sola
5. Botón cambia a "Detener conversación" para finalizar

**Estado de la app:**
La UI no define modelos propios: guarda en `st.session_state` la `Conversation` del
dominio y delega el turno completo en `application/voice_turn.py`. El panel lateral
construye un `Settings` que se pasa al composition root.

### `application/` y `kernel/` — Composición e inyección de dependencias

**`kernel/settings.py`** — Carga `config/settings.toml` en dataclasses (`Settings`,
`LLMSettings`, `STTSettings`, `TTSSettings`, `VADSettings`, `KeyboardSettings`) con
defaults, alias legacy y relleno de API keys desde el entorno.

**`application/providers.py`** — Composition root. `build_llm/build_stt/build_tts/build_vad`
traducen la configuración a adapters concretos, y `Providers.from_settings()` devuelve
el bundle LLM + STT + TTS. Es el **único** módulo que menciona clases concretas de
`infrastructure/`.

**`application/voice_turn.py`** — Caso de uso `run_voice_turn()`: transcribe el audio,
recorta el historial, pide respuesta al LLM y la sintetiza. Cualquier interfaz (CLI,
Streamlit, API) debe llamar aquí en vez de reimplementar la cadena.

## Estructura del proyecto

```
fluent-speak/
├── config/                          # Configuración del proyecto
│   └── settings.toml               # Settings de providers
├── src/fluent_speak/
│   ├── domain/                     # Core del dominio (estable)
│   │   ├── model/                  # Modelos de dominio
│   │   │   ├── conversation.py     # Conversation, Message, VoiceSettings
│   │   │   └── message.py
│   │   ├── port/                   # Interfaces (ports)
│   │   │   ├── llm_port.py         # LLMProvider protocol
│   │   │   ├── stt_port.py         # SpeechToTextProvider protocol
│   │   │   ├── tts_port.py         # TextToSpeechProvider protocol
│   │   │   └── vad_port.py         # VoiceActivityDetector protocol
│   │   └── service/                # Lógica de negocio
│   │       └── conversation_service.py
│   ├── infrastructure/             # Adapters externos
│   │   ├── llm/                    # Implementaciones LLM
│   │   ├── stt/                    # Implementaciones STT
│   │   ├── tts/                    # Implementaciones TTS
│   │   ├── vad/                    # Implementaciones VAD
│   │   └── audio/                  # Captura de micrófono
│   ├── adapters/                   # Interfaces de usuario
│   │   ├── cli/commands.py         # CLI (typer)
│   │   └── streamlit_components/   # UI con Streamlit
│   ├── application/                # Composición y casos de uso
│   │   ├── providers.py            # Composition root
│   │   └── voice_turn.py           # Caso de uso STT→LLM→TTS
│   ├── kernel/
│   │   └── settings.py             # Carga de config/settings.toml
│   └── shared/                     # Utilidades transversales
│       ├── audio_utils.py
│       └── logger_config.py
├── tests/
│   ├── unit/                       # Dominio, settings, providers, helpers
│   └── integration/                # Turno completo con dobles de los ports
├── pyproject.toml                  # Dependencias y configuración
└── README.md
```

## Desarrollo

### Ejecutar tests

```bash
pytest tests/ -v                 # suite completa
pytest tests/unit -v             # solo unitarios
pytest tests/integration -v      # turno completo con dobles de los ports
```

Los tests no necesitan torch, pyaudio, webrtcvad ni red: todos los adapters importan
sus dependencias pesadas de forma perezosa. Al añadir un adapter, mantené esa regla
o romperás la suite en máquinas sin esos paquetes.

### Linting con ruff

```bash
ruff check src/ tests/
ruff format src/ tests/
```

### Agregar un nuevo proveedor LLM

1. Crear `infrastructure/llm/nuevo_provider.py`:

```python
from fluent_speak.domain.port.llm_port import LLMProvider, Message
from typing import Sequence, AsyncIterator

class NuevoLLM(LLMProvider):
    async def generate(
        self,
        messages: Sequence[Message],
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> str:
        # Tu implementación aquí
        ...
    
    async def generate_stream(
        self,
        messages: Sequence[Message],
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[str]:
        # Tu implementación aquí
        ...
    
    async def list_available_models(self) -> list[str]:
        return ["modelo1", "modelo2"]
```

2. Registrarlo en `build_llm()` de `application/providers.py`:

```python
if provider == "nuevo_llm":
    from fluent_speak.infrastructure.llm.nuevo_provider import NuevoLLM

    return NuevoLLM(NuevoConfig(api_key=cfg.api_key, model=cfg.model))
```

3. Actualizar `config/settings.toml`:

```toml
[llm]
provider = "nuevo_llm"
```

### Agregar un nuevo proveedor STT

1. Crear `infrastructure/stt/nuevo_provider.py`:

```python
from fluent_speak.domain.port.stt_port import SpeechToTextProvider, Transcript

class NuevoSTT(SpeechToTextProvider):
    async def transcribe(
        self, audio_data: bytes, sample_rate: int = 16000, language: str | None = None, **kwargs
    ) -> Transcript:
        # Tu implementación aquí
        ...
```

2. Registrarlo en `build_stt()` de `application/providers.py`:

```python
if cfg.provider == "nuevo_stt":
    from fluent_speak.infrastructure.stt.nuevo_provider import NuevoSTT

    return NuevoSTT()
```

3. Actualizar `config/settings.toml`:

```toml
[stt]
provider = "nuevo_stt"
```

### Agregar un nuevo proveedor TTS

1. Crear `infrastructure/tts/nuevo_provider.py`:

```python
from fluent_speak.domain.port.tts_port import SynthesisResult, TextToSpeechProvider

class NuevoTTS(TextToSpeechProvider):
    async def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **kwargs
    ) -> SynthesisResult:
        # Tu implementación aquí
        ...
```

2. Registrarlo en `build_tts()` de `application/providers.py`:

```python
if provider == "nuevo_tts":
    from fluent_speak.infrastructure.tts.nuevo_provider import NuevoTTS

    return NuevoTTS()
```

3. Actualizar `config/settings.toml`:

```toml
[tts]
provider = "nuevo_tts"
```

## Cómo probar

### Solo UI (sin dependencias externas)

```bash
cd fluent-speak
python -m venv .venv && source .venv/bin/activate
pip install -e .
streamlit run src/fluent_speak/adapters/streamlit_components/app.py
```

La UI arranca sin proveedores configurados: puedes probar selects, sliders, estados y
navegación. Para completar un turno necesitas al menos un LLM alcanzable y el modelo
de STT descargado.

### Con LLM local (Ollama recomendado)

```bash
# 1. Instalar Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1

# 2. Instalar dependencias del proyecto
cd fluent-speak && source .venv/bin/activate && pip install -e .

# 3. Ejecutar Streamlit y seleccionar "ollama" en el panel lateral
streamlit run src/fluent_speak/adapters/streamlit_components/app.py
```

### Con OpenAI (requiere API key)

En la UI: selecciona provider = "openai", ingresa tu `sk-...` API key.

## Limitaciones actuales

| Componente | Estado | Notas |
|------------|--------|-------|
| LLM adapters | ✅ Implementados | OpenAI, Ollama, Groq |
| STT adapter | ✅ Implementado | faster-whisper |
| TTS adapters | ✅ Implementados | edge-tts (MP3), Coqui-TTS (WAV) |
| VAD adapter | ✅ Implementado | webrtcvad; sin entry point que lo dispare |
| Configuración | ✅ Implementada | `kernel/settings.py` + `fluent-speak config` |
| Composition root | ✅ Implementado | `application/providers.py` |
| Streamlit UI | ✅ Flujo completo | Graba en el navegador, no desde el micrófono local |
| CLI | ✅ Implementada | `ui`, `config`, `devices`, `models` |
| Tests | ✅ Unit + integration | Sin red ni modelos; los adapters reales no se ejercitan |
| Micrófono local + tecla global | 🚧 Pendiente | F9 / Ctrl+Space con `pynput` |

## Roadmap

- [x] Estructura del proyecto (hexagonal architecture)
- [x] Modelos de dominio (`Message`, `Conversation`, `VoiceSettings`)
- [x] Ports de interfaz (`LLMProvider`, `SpeechToTextProvider`, `TextToSpeechProvider`, `VoiceActivityDetector`)
- [x] Service de conversación
- [x] Utilidades de audio y logging
- [x] Adapter LLM - OpenAI
- [x] Adapter LLM - Ollama
- [x] Adapter LLM - Groq
- [x] Adapter STT - faster-whisper
- [x] Adapter TTS - edge-tts
- [x] Adapter TTS - Coqui-TTS
- [x] Adapter VAD - webrtcvad
- [x] Carga de configuración (`config/settings.toml`)
- [x] Composition root e inyección de dependencias
- [x] Caso de uso del turno de voz (STT → LLM → TTS)
- [x] UI con Streamlit completa (flujo end-to-end vía navegador)
- [x] CLI (`ui`, `config`, `devices`, `models`)
- [x] Tests unitarios e integration tests
- [ ] Captura de micrófono local con tecla global (F9 / Ctrl+Space)
- [ ] Reproducción por altavoz fuera del navegador
- [ ] Docker support

## Licencia

Por definir.

## Contribuciones

Las contribuciones son bienvenidas. Por favor, seguir el estilo del proyecto (ruff) y añadir tests para nuevas funcionalidades.