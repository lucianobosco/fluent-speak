# fluent-speak

**Programa con la voz** — asistente de programación conversacional basado en voz (STT → LLM → TTS).

## Resumen del proyecto

`fluent-speak` es un framework Python para crear asistentes de programación interactivos por voz. La arquitectura sigue los principios de **Clean Architecture** y **DDD** (Domain-Driven Design), separando el dominio (conversaciones, mensajes) de los adapters externos (LLM providers, STT/TTS engines, VAD).

**Índice:** [Instalación](#instalación) · [Configuración](#configuración) · [Uso](#uso) ·
[Arquitectura](#arquitectura-del-sistema) · [Capas](#capas-del-proyecto) ·
[Estructura](#estructura-del-proyecto) · [Desarrollo](#desarrollo) ·
[Cómo probar](#cómo-probar) · [Limitaciones](#limitaciones-actuales) ·
[Roadmap](#roadmap) · [Docker](#docker)

### Características principales

- **Arquitectura hexagonal (ports & adapters)**: Fácil cambio de proveedores STT, TTS y LLM sin modificar el núcleo del dominio
- **Detección de actividad de voz**: Adapter WebRTC VAD para detectar inicio y fin del habla
- **Activación con tecla global**: prevista (F9 / Ctrl+Space), todavía sin implementar
- **UI con Streamlit**: Interfaz web interactiva para monitorear y controlar la conversación
- **Dos interfaces, un solo flujo**: UI web con Streamlit y CLI (`fluent-speak listen`)
  comparten el mismo caso de uso
- **Todo en contenedores**: app, LLM y modelos, con el micrófono del host accesible en Linux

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

La vía corta, si tenés `make`:

```bash
make            # lista todo lo que se puede hacer
make setup      # entorno virtual + dependencias
make ui         # abre la interfaz; los modelos se eligen ahí dentro
```

`make ui` instala solo si hace falta, así que en una máquina limpia es el único
comando que necesitás. A mano es lo mismo en tres pasos:

```bash
cd fluent-speak
python -m venv .venv
source .venv/bin/activate
pip install -e .              # núcleo: ollama + faster-whisper + edge-tts
```

O con Docker, sin instalar nada en el host: `make up`, o ver [Docker](#docker).

### Atajos del Makefile

| Objetivo | Qué hace |
|----------|----------|
| `make setup` | Entorno virtual e instalación (`EXTRAS=cloud,dev`) |
| `make setup-mic` | Añade el micrófono local; avisa si falta `portaudio19-dev` |
| `make ui` | Abre la interfaz web (`PORT=8501`) |
| `make listen` | Conversación por voz en la terminal |
| `make config` / `devices` / `models` | Diagnóstico |
| `make test` / `lint` / `fmt` | Lo mismo que ejecuta el CI |
| `make up` / `down` / `logs` / `shell` | El stack en Docker |
| `make pull` | Descarga el modelo del LLM (`MODEL=llama3.1`) |
| `make mic` | Voz dentro del contenedor (solo Linux) |
| `make clean` / `reset` | Cachés / además el entorno virtual |

El extra `mic` no entra en el `setup` por defecto porque `pyaudio` se compila y
necesita las cabeceras de portaudio; en una máquina sin ellas la instalación
fallaría entera. Por eso va en su propio objetivo.

### Extras opcionales

El núcleo cubre la configuración por defecto. Lo demás va aparte para no
arrastrar gigabytes que no vas a usar:

| Extra | Instala | Cuándo lo necesitás |
|-------|---------|---------------------|
| `cloud` | `openai` | LLM en OpenAI o Groq (Groq usa el mismo SDK) |
| `mic` | `pyaudio`, `webrtcvad-wheels`, `sounddevice`, `pynput` | `fluent-speak listen` con el micrófono local |
| `tts-local` | `coqui-tts` | TTS offline. **Arrastra torch** (~2,5 GB con CUDA) |
| `dev` | `pytest`, `pytest-asyncio`, `ruff` | Desarrollo |
| `all` | todo lo anterior | |

```bash
pip install -e ".[cloud,mic]"
pip install -e ".[dev]"
```

**faster-whisper no necesita torch**: usa CTranslate2. Torch solo entra con
`tts-local`. Si no tenés GPU, instalá antes la rueda de CPU para ahorrar 2 GB:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Ollama corre aparte, como servidor: descargalo de [ollama.com](https://ollama.com)
o usá el contenedor del compose.

## Configuración

### Archivo de configuración

`config/settings.toml` es la fuente de verdad de los valores por defecto. Lo lee
`kernel/settings.py`: si el fichero no existe se usan los defaults y las claves
desconocidas se ignoran con un aviso.

Precedencia: **entorno > fichero > defaults**. Las variables que pisan el TOML son
`OPENAI_API_KEY`, `GROQ_API_KEY` y `OLLAMA_HOST` — eso es lo que permite apuntar el
contenedor a `http://ollama:11434` sin tocar el fichero. El propio fichero se busca
en `$FLUENT_SPEAK_SETTINGS`, luego `./config/settings.toml`, luego junto al repo.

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
input_gain = 1.0              # Volumen del micrófono: 2.0 lo duplica, 0.5 lo baja

[keyboard]
toggle_key = "f9"         # Reservado: la tecla global aún no está implementada
```

Para ver la configuración resuelta: `fluent-speak config`.

## Uso

### Iniciar la aplicación

```bash
fluent-speak ui            # lanza la interfaz Streamlit
fluent-speak listen        # conversación por voz desde el micrófono local
fluent-speak config        # muestra la configuración efectiva
fluent-speak devices       # lista los micrófonos disponibles
fluent-speak models        # lista los modelos del proveedor LLM configurado

# Equivalente a `fluent-speak ui`:
streamlit run src/fluent_speak/adapters/streamlit_components/app.py
```

### Controles

| Acción | Control |
|--------|---------|
| Empezar a hablar | Botón **Nueva conversación** (deja el micrófono escuchando) |
| Enviar una frase | No hay que hacer nada: se envía tras la pausa de silencio |
| Terminar | Botón **Terminar conversación** |
| Volumen, pausa, modelos, voz | Panel lateral |

> La UI captura el micrófono **de la máquina donde corre el proceso**, no el del
> navegador. Es lo natural cuando la usás en tu equipo; si la abrís desde otro,
> seguirá grabando donde vive el proceso.

### Flujo de interacción

1. Pulsá **Nueva conversación**: el micrófono queda escuchando
2. Hablá normal. Al callarte durante la pausa configurada (1,5 s por defecto) se
   cierra la frase y se envía
3. STT transcribe → LLM responde → TTS sintetiza y suena por los altavoces
4. Cada respuesta queda con su reproductor para volver a escucharla
5. Pulsá **Terminar conversación** para soltar el micrófono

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

**`ConversationStatus`** (`StrEnum`)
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
- **Requisitos**: extra `mic` (`webrtcvad-wheels`, `pyaudio`) — sin descarga de modelos
- **Métodos implementados**:
  - `listen(on_speech_start, on_speech_end, on_audio_chunk, silence_threshold_seconds)`:
    captura el micrófono en un hilo aparte (no bloquea el event loop) y notifica
    inicio/fin de habla. Los callbacks se ejecutan en ese hilo
  - `list_available_microphones()` → lista de dispositivos de entrada (índice, nombre, sample rate)
  - `stop()` → detiene la captura desde otro hilo; también sirve como context manager

#### Reproducción de audio

**`infrastructure/audio/playback.py`**
- **Responsabilidad**: reproducir la respuesta sintetizada en la CLI
- No tiene port de dominio: reproducir es un detalle de la interfaz, igual que
  `st.audio` lo es de la web
- Delega en el primer reproductor disponible del sistema (`ffplay`, `mpv`, `paplay`,
  `aplay`, `mpg123`) en vez de añadir otra dependencia binaria

### `adapters/` — Interfaces de usuario

| Directorio | Responsabilidad | Estado |
|------------|----------------|--------|
| `cli/` | CLI del proyecto (entry point: `fluent-speak`) | ✅ `ui`, `listen`, `config`, `devices`, `models` |
| `streamlit_components/` | UI conversacional con Streamlit | ✅ Implementado |

#### CLI (`adapters/cli/commands.py`)

`fluent-speak listen` es la otra interfaz completa: monta el VAD, delega en
`run_listen_session()` e imprime y reproduce cada turno. El resto de comandos son
de diagnóstico (`config`, `devices`, `models`) o lanzan la UI (`ui`).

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
construye un `Settings` que se pasa al composition root. El audio ya procesado se
identifica por hash, porque Streamlit re-ejecuta el script entero en cada interacción
y si no se reenviaría el mismo turno una y otra vez.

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

**`application/listen_session.py`** — `run_listen_session()`: escucha continua con el
VAD, un turno por frase. La presentación se inyecta con `on_turn`, así que la CLI pone
los colores y la reproducción, y la sesión se puede probar con dobles.

## Estructura del proyecto

```
fluent-speak/
├── config/
│   └── settings.toml               # Configuración de los providers
├── src/fluent_speak/
│   ├── domain/                     # Core del dominio (estable)
│   │   ├── model/
│   │   │   ├── conversation.py     # Conversation, Message, VoiceSettings
│   │   │   └── message.py          # Shim deprecado, reexporta Message
│   │   ├── port/                   # Interfaces (protocolos)
│   │   │   ├── llm_port.py         # LLMProvider
│   │   │   ├── stt_port.py         # SpeechToTextProvider + Transcript
│   │   │   ├── tts_port.py         # TextToSpeechProvider + SynthesisResult
│   │   │   └── vad_port.py         # VoiceActivityDetector
│   │   └── service/
│   │       └── conversation_service.py
│   ├── infrastructure/             # Adapters externos
│   │   ├── llm/                    # openai, ollama, groq
│   │   ├── stt/                    # faster_whisper
│   │   ├── tts/                    # edge_tts, coqui
│   │   ├── vad/                    # webrtc (captura de micrófono incluida)
│   │   └── audio/playback.py       # Reproducción para la CLI
│   ├── application/                # Composición y casos de uso
│   │   ├── providers.py            # Composition root
│   │   ├── voice_turn.py           # Un turno: STT→LLM→TTS
│   │   └── listen_session.py       # Escucha continua sobre voice_turn
│   ├── kernel/
│   │   └── settings.py             # Carga de config/settings.toml
│   ├── adapters/                   # Interfaces de usuario
│   │   ├── cli/commands.py         # CLI (typer)
│   │   └── streamlit_components/   # UI con Streamlit + medidor de volumen
│   └── shared/                     # Utilidades transversales
│       ├── audio_utils.py          # PCM→WAV, troceado
│       └── logger_config.py        # loguru
├── tests/
│   ├── fakes.py                    # Dobles de los ports, compartidos
│   ├── unit/                       # Dominio, settings, providers, helpers
│   └── integration/                # Turno y sesión de escucha con dobles
├── .github/workflows/ci.yml        # Lint, formato, tests y build de la imagen
├── Dockerfile                      # Imagen por perfiles (--build-arg EXTRAS)
├── docker-compose.yml              # app + ollama + perfil `mic`
├── pyproject.toml                  # Dependencias, extras y config de ruff
├── CLAUDE.md                       # Notas para agentes que trabajen en el repo
├── IMPLEMENTATION_PLAN.md          # Plan original (histórico)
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

De menos a más compromiso. Los tres caminos asumen el entorno virtual ya creado
(ver [Instalación](#instalación)).

### 1. Solo la UI, sin proveedores

```bash
fluent-speak ui
```

Arranca y se navega sin nada configurado: selects, sliders y estados funcionan.
Para completar un turno hace falta un LLM alcanzable; el modelo de STT se descarga
solo la primera vez que transcribís.

### 2. Todo local con Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1
fluent-speak ui          # el panel lateral ya viene con "ollama" seleccionado
```

Comprobá que el servidor responde antes de hablar: `fluent-speak models` lista los
modelos que ve. Si devuelve vacío, el problema es Ollama, no la app.

### 3. Con un proveedor en la nube

```bash
pip install -e ".[cloud]"
export OPENAI_API_KEY=sk-...   # o GROQ_API_KEY
fluent-speak ui                # elegí "openai" o "groq" en el panel lateral
```

La clave también se puede escribir en el panel lateral si preferís no exportarla.

### Por voz, desde la terminal

```bash
pip install -e ".[mic]"
fluent-speak devices     # comprobá que se ve tu micrófono
fluent-speak listen      # hablá; Ctrl+C para salir
```

Usá auriculares: todavía no hay cancelación de eco.

### Sin instalar nada

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.1
```

Ver [Docker](#docker).

## Limitaciones actuales

| Componente | Estado | Notas |
|------------|--------|-------|
| LLM adapters | ✅ Implementados | OpenAI, Ollama, Groq |
| STT adapter | ✅ Implementado | faster-whisper |
| TTS adapters | ✅ Implementados | edge-tts (MP3), Coqui-TTS (WAV) |
| VAD adapter | ✅ Implementado | webrtcvad, lo dispara `fluent-speak listen` |
| Configuración | ✅ Implementada | `kernel/settings.py` + `fluent-speak config` |
| Composition root | ✅ Implementado | `application/providers.py` |
| Streamlit UI | ✅ Flujo completo | Graba en el navegador |
| CLI | ✅ Implementada | `ui`, `listen`, `config`, `devices`, `models` |
| Micrófono local | ✅ `fluent-speak listen` | VAD → STT → LLM → TTS → altavoces |
| Docker | ✅ Imagen + compose | Micrófono pasable al contenedor solo en Linux |
| Tests | ✅ Unit + integration | Sin red ni modelos; los adapters reales no se ejercitan |
| CI | ✅ GitHub Actions | Lint, formato y tests en 3.11 y 3.12 + build de la imagen |
| Tecla global (F9) | 🚧 Pendiente | `pynput`; hoy el turno lo abre el VAD |
| Cancelación de eco | 🚧 Pendiente | Usá auriculares o el asistente se oye a sí mismo |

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
- [x] CLI (`ui`, `listen`, `config`, `devices`, `models`)
- [x] Tests unitarios e integration tests
- [x] Captura de micrófono local (`fluent-speak listen`)
- [x] Reproducción por altavoz fuera del navegador
- [x] Docker support (imagen por perfiles + compose con Ollama)
- [x] CI en GitHub Actions
### Pendiente: volver a lo que ya funcionaba, y mejor

Antes de este proyecto había un sistema de dictado propio que funcionaba muy
bien. Se desmontó (copia en `~/backup-dictado-*.tar.gz`) para rehacerlo aquí.
Lo que tenía y aquí falta, por orden de impacto:

- [ ] **Adapter de Anthropic**: hoy responde un modelo local de 8B; aquello
      hablaba con Claude. Es la diferencia de calidad más grande y no la arregla
      ninguna optimización
- [ ] **Verificación de locutor**: solo reaccionar a la voz del dueño. El
      backup trae `identidad.py` con un ResNet34 de VoxCeleb en ONNX y el
      embedding de referencia ya enrolado
- [ ] **Tecla global** en vez de detección de silencio: decidir vos cuándo
      empieza y termina el turno es mejor que un VAD adivinando
- [ ] **Demonio** en vez de pestaña de navegador. Streamlit re-ejecuta el script
      entero en cada interacción y la escucha continua vive en un hilo con la UI
      preguntándole cada 0,4 s: es pelearse con el framework
- [ ] **TTS local**: el backup trae la voz `es_AR-daniela-high` en formato
      Piper. edge-tts cuesta ~0,9 s de red por respuesta

- [ ] Tecla global (F9 / Ctrl+Space) para abrir y cerrar el turno
- [ ] Respuesta en streaming (los adapters ya exponen `generate_stream`, nadie lo usa)
- [ ] Persistir la conversación entre recargas
- [ ] Cancelación de eco para poder usar altavoces

## Docker

La pila entera corre en contenedores: la app, Ollama y las cachés de modelos.

```bash
docker compose up -d                              # app en http://localhost:8501 + ollama
docker compose exec ollama ollama pull llama3.1   # solo la primera vez
```

Los modelos **no** se hornean en la imagen: viven en volúmenes nombrados
(`models` para Whisper/Coqui, `ollama` para el LLM). La primera ejecución los
descarga y las siguientes arrancan en segundos, sin reconstruir nada al tocar
el código.

### Perfiles de imagen

El tamaño depende de lo que instales, vía `--build-arg EXTRAS`:

| EXTRAS | Incluye | Tamaño |
|--------|---------|--------|
| *(vacío)* | ollama + faster-whisper + edge-tts | 1,38 GB |
| `cloud,mic` | + OpenAI/Groq + captura de micrófono | 1,41 GB |
| `tts-local` | + Coqui TTS (arrastra torch) | 2,9 GB |

**faster-whisper no necesita torch** — usa CTranslate2. Torch solo entra con
`tts-local`, y el Dockerfile instala en ese caso la rueda de CPU (la de CUDA
pesa unos 2,5 GB de más).

El extra `tts-local` fija `transformers<5` e instala `coqui-tts[codec]`: son dos
restricciones que coqui-tts no declara y sin las cuales `from TTS.api import TTS`
falla nada más importar.

### Micrófono local desde el contenedor (solo Linux)

En Linux se puede pasar el audio del host al contenedor y usar el micrófono de
verdad, no el del navegador:

```bash
docker compose --profile mic run --rm mic
```

El servicio `mic` monta `/dev/snd`, añade el contenedor al grupo `audio` y pasa
el socket de PulseAudio/PipeWire. Dentro corre `fluent-speak listen`, que escucha
con el VAD y responde en voz por los altavoces del host.

Comprobá qué ve el contenedor con `docker compose --profile mic run --rm mic devices`.

Limitaciones honestas:

- **Solo Linux.** Docker Desktop en macOS y Windows corre en una VM sin
  passthrough de audio: ahí el micrófono local no es posible y hay que usar la UI
  web, que graba en el navegador.
- **Sin cancelación de eco.** El bucle ignora lo que entra mientras habla el
  asistente, pero si usás altavoces en vez de auriculares la cola de la respuesta
  puede colarse en el siguiente turno.
- `XDG_RUNTIME_DIR` y `HOME` tienen que estar definidos en la shell que lanza el
  compose (lo están en cualquier sesión de escritorio normal).

### GPU

Descomentá el bloque `deploy.resources` de `ollama` en `docker-compose.yml` y
arrancá con `nvidia-container-toolkit` instalado en el host. El `device = "auto"`
de la configuración hace que Whisper y Coqui usen la tarjeta si la ven, así que
la misma imagen sirve con y sin GPU.

### ¿Todo offline?

Casi. Con Ollama + faster-whisper + Coqui no sale ni un byte a internet una vez
descargados los modelos. Con la configuración por defecto queda una llamada
saliente: **edge-tts sintetiza en los servidores de Microsoft**. Si necesitás
aislamiento total, cambiá a `tts.provider = "coqui_tts"` y construí con
`EXTRAS=tts-local`.

## Licencia

Por definir.

## Contribuciones

Las contribuciones son bienvenidas. Seguí el estilo del proyecto (`ruff check` y
`ruff format`, que el CI verifica) y añadí tests para lo que toques.
