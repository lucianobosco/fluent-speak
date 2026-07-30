# fluent-speak

**Programa con la voz** — asistente de programación conversacional basado en voz (STT → LLM → TTS).

## Resumen del proyecto

`fluent-speak` es un framework Python para crear asistentes de programación interactivos por voz. La arquitectura sigue los principios de **Clean Architecture** y **DDD** (Domain-Driven Design), separando el dominio (conversaciones, mensajes) de los adapters externos (LLM providers, STT/TTS engines, VAD).

### Características principales

- **Activación con tecla F9**: La conversación se inicia y finaliza presionando la tecla F9
- **Detección de silencio vocal**: Los mensajes se envían automáticamente tras detectar un periodo de silencio en tu voz
- **Arquitectura hexagonal (ports & adapters)**: Fácil cambio de proveedores STT, TTS y LLM sin modificar el núcleo del dominio
- **UI con Streamlit**: Interfaz web interactiva para monitorear y controlar la conversación
- **Standalone + compatible con Cline**: Diseñado para funcionar como aplicación independiente pero preparado para integrarse con Cline durante el desarrollo

### Flujo de la conversación

```
[F9 presionado] → [Grabación activa] → [Hablas al micrófono]
                                            ↓
                                    [VAD detecta habla]
                                            ↓
                                    [Silencio detectado]
                                            ↓
                    [STT transcribe] ← [F9 presionado de nuevo para detener]
                                            ↓
                                    [LLM genera respuesta]
                                            ↓
                                    [TTS sintetiza voz]
                                            ↓
                              [Audio reproducido → [F9 para terminar]]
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

Crea un archivo `config/settings.toml` en la raíz del proyecto:

```toml
[llm]
provider = "ollama"  # "openai", "ollama", "groq"
model = "llama3.1"
api_key = ""         # Dejar vacío si el provider no lo requiere

[stt]
provider = "faster_whisper"  # "faster_whisper"
model = "base"              # "tiny", "base", "small", "medium", "large"
language = "es"

[tts]
provider = "edge_tts"       # "edge_tts", "coqui_tts"
voice = "es-ES-AlvaroNeural"

[vad]
provider = "webrtcvad"      # "webrtcvad"
silence_threshold_ms = 1500  # ms de silencio antes de enviar mensaje

[keyboard]
toggle_key = "f9"           # Tecla para iniciar/terminar conversación
```

## Uso

### Iniciar la aplicación

```bash
# Desde CLI
fluent-speak

# O directamente con Streamlit
streamlit run src/fluent_speak/adapters/streamlit_components/app.py
```

### Controles

| Acción | Control |
|--------|---------|
| Iniciar conversación | Presionar **F9** |
| Detener conversación | Presionar **F9** nuevamente |
| Ver historial | Panel lateral en Streamlit |

### Flujo de interacción

1. Presiona **F9** para iniciar la grabación del micrófono
2. Habla normalmente — el VAD detectará cuándo empiezas y terminas de hablar
3. Tras detectar silencio, tu mensaje se envía automáticamente al LLM
4. El LLM genera una respuesta que se sintetiza en voz
5. Presiona **F9** nuevamente para detener la conversación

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

# En el composition root (kernel/app.py):
llm_provider: LLMProvider = OpenAILLM(api_key="sk-...")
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
class SpeechToTextProvider(Protocol):
    async def transcribe(self, audio_data: bytes) -> str:
        """Transcribe audio PCM crudo (16kHz, mono) a texto."""
```

**`TextToSpeechProvider`** (`tts_port.py`)
Interfaz para motores TTS (Coqui-TTS, edge-tts, etc.).

```python
class TextToSpeechProvider(Protocol):
    async def speak(self, text: str) -> bytes:
        """Convierte texto a audio sintetizado (PCM, 16kHz, mono)."""
```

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
  - `transcribe(audio_data)` → `str`: Convierte PCM raw a numpy array → Whisper inference → texto en idioma configurado

#### TTS Providers

**edge-tts** (`infrastructure/tts/edge_tts_voice.py`)
- **Port**: `TextToSpeechProvider`
- **Voz por defecto**: `es-ES-AlvaroNeural` (español de España)
- **Requisitos**: `edge-tts` — servicio gratuito de Microsoft Edge
- **Métodos implementados**:
  - `synthesize(text, voice)` → `bytes`: Llama a edge-tts API → audio MP3 en memoria
  - `list_available_voices()` → `list[str]`: Consulta voces disponibles vía `edge_tts.list_voices()`

**Coqui-TTS** (`infrastructure/tts/coqui_voice.py`)
- **Port**: `TextToSpeechProvider`
- **Modelo por defecto**: configurable (TTS model + voice checkpoint)
- **Requisitos**: `coqui-tts`, modelo TTS descargado previamente
- **Métodos implementados**:
  - `synthesize(text, model, voice_checkpoint)` → `bytes`: Coqui TTS inference → PCM audio bytes
  - `list_available_voices()` → `list[str]`: List voices en el modelo cargado

#### VAD Provider

**webrtcvad** (`infrastructure/vad/webrtc_vad.py`)
- **Port**: `VoiceActivityDetector`
- **Umbral por defecto**: `1.5` segundos de silencio
- **Requisitos**: `webrtcvad`, `pyaudio` — sin descarga de modelos
- **Métodos implementados**:
  - `listen(on_speech_start, on_speech_end, silence_threshold)` → escucha micrófono con WebRTC VAD Level 0-3 + umbral de silencio configurable
  - `list_available_microphones()` → lista dispositivos de entrada disponibles

#### Audio Capture

**pyaudio** (`infrastructure/audio/mic_capture.py`)
- **Responsabilidad**: Captura audio del micrófono en formato PCM raw (16kHz, mono, 16-bit)
- **Métodos implementados**:
  - `capture()` → Iterator[bytes]: Streaming continuo de chunks de audio desde el micrófono
  - `list_microphones()` → lista dicts con nombre e índice de cada dispositivo

### `adapters/` — Interfaces de usuario

| Directorio | Responsabilidad | Estado |
|------------|----------------|--------|
| `cli/` | CLI del proyecto (entry point: `fluent-speak`) | Estructura base |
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
- Historial de mensajes con iconos por rol (👤 user, 🤖 assistant, ⚙️ system)
- Estado actual: IDLE / RECORDING / PROCESSING / SPEAKING
- Botón principal "Iniciar/Detener conversación (F9)"
- Panel expandible con info del historial

**Flujo de interacción en UI:**
1. Configurar providers en panel lateral
2. Click "Iniciar conversación" o presionar F9
3. Hablar — VAD detecta inicio/fin de voz automáticamente
4. Tras silencio → STT transcribe → LLM genera respuesta → TTS sintetiza
5. Botón cambia a "Detener conversación" para finalizar

**Estado de la app (`AppState`):**
- `conversation_id`: identificador único (hex 8 chars)
- `messages`: lista de `Message` con role, content, timestamp
- `status`: ConversationStatus enum
- `is_listening`: booleano del estado de grabación
- `audio_config`: dict con toda la configuración de providers

> **Estado actual:** Todos los adapters están implementados y listos para usarse. Solo falta conectar el flujo completo de audio (micrófono → STT → LLM → TTS → speaker).

### `application/` y `kernel/` — Composición e inyección de dependencias

Estructura preparada para el composition root y DI container que conectará todos los componentes.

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
│   │   ├── cli/                    # CLI entry point
│   │   └── streamlit_components/   # UI con Streamlit
│   ├── application/                # Composition root + DI
│   ├── kernel/                     # Inyección de dependencias
│   └── shared/                     # Utilidades transversales
│       ├── audio_utils.py
│       └── logger_config.py
├── tests/
│   ├── unit/
│   └── integration/
├── pyproject.toml                  # Dependencias y configuración
└── README.md
```

## Desarrollo

### Ejecutar tests

```bash
pytest tests/ -v
```

### Linting con ruff

```bash
ruff check src/fluent_speak/
ruff format src/fluent_speak/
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

2. Inyectar en el composition root (`application/` o `kernel/`):

```python
from .infrastructure.llm.nuevo_provider import NuevoLLM

llm_provider: LLMProvider = NuevoLLM(api_key="...")
```

3. Actualizar `config/settings.toml`:

```toml
[llm]
provider = "nuevo_llm"
```

### Agregar un nuevo proveedor STT

1. Crear `infrastructure/stt/nuevo_provider.py`:

```python
from fluent_speak.domain.port.stt_port import SpeechToTextProvider

class NuevoSTT(SpeechToTextProvider):
    async def transcribe(self, audio_data: bytes) -> str:
        # Tu implementación aquí
        ...
```

2. Inyectar en el composition root:

```python
from .infrastructure.stt.nuevo_provider import NuevoSTT

stt_provider: SpeechToTextProvider = NuevoSTT()
```

3. Actualizar `config/settings.toml`:

```toml
[stt]
provider = "nuevo_stt"
```

### Agregar un nuevo proveedor TTS

1. Crear `infrastructure/tts/nuevo_provider.py`:

```python
from fluent_speak.domain.port.tts_port import TextToSpeechProvider

class NuevoTTS(TextToSpeechProvider):
    async def speak(self, text: str) -> bytes:
        # Tu implementación aquí
        ...
```

2. Inyectar en el composition root:

```python
from .infrastructure.tts.nuevo_provider import NuevoTTS

tts_provider: TextToSpeechProvider = NuevoTTS()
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

La UI funciona completamente — puedes probar selects, sliders, estados y navegación.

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
| TTS adapters | ✅ Implementados | edge-tts, Coqui-TTS |
| VAD adapter | ✅ Implementado | webrtcvad |
| Streamlit UI | ✅ Estructura lista | Falta conectar audio real |
| Micrófono/F9 | 🚧 Pendiente | Flujo end-to-end por implementar |
| Tests | 🚧 Pendiente | Unit + integration |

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
- [ ] Captura de micrófono con detección F9
- [ ] UI con Streamlit completa (flujo end-to-end)
- [ ] Tests unitarios e integration tests
- [ ] Docker support

## Licencia

Por definir.

## Contribuciones

Las contribuciones son bienvenidas. Por favor, seguir el estilo del proyecto (ruff) y añadir tests para nuevas funcionalidades.