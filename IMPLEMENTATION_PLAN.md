# Plan de Implementación - fluent-speak

> **Documento histórico.** Es el plan original, no el estado actual del proyecto.
> Para lo que hace el código hoy, mirá el [README](README.md).
>
> Diferencias conocidas con la implementación:
>
> | Decisión del plan | Estado real |
> |---|---|
> | Integración con Cline | No implementada; no hay ni una línea |
> | Ctrl+Space para abrir y cerrar el turno | Sin tecla global: el turno lo abre y cierra el VAD |
> | Reproducción con `<audio>` HTML5 en base64 | La UI usa `st.audio`; la CLI, un reproductor del sistema |
> | System prompt configurable en `settings.toml` | Constante en `application/voice_turn.py` |
> | Adapters primero, UI después, siempre con cobertura | Los adapters se escribieron sin tests; llegaron después |

## Decisiones de Diseño (Tomadas con el Usuario)

### 1. Integración con Cline
- El proyecto debe ser **standalone** pero también servir como **input para Cline**
- Output formato compatible con Cline's input (para que el usuario pueda dar instrucciones por voz a Cline sin estar en el ordenador)
- No necesitamos integrar directamente con la API de Cline, solo producir output que Cline pueda consumir

### 2. Audio TTS playback
- Usar `<audio>` HTML5 con autoplay en Streamlit
- La UI contendrá: métricas de conversación, historial, controles, y reproductor de audio
- Se generará un base64 audio/WAV streamable para el componente Streamlit

### 3. Tecla de activación
- **Ctrl+Space** en lugar de F9 (no requiere permisos root)
- Función dual: iniciar grabación / detener grabación

### 4. System prompt
- Se usará un system prompt optimizado para programación, basado en mejores prácticas de prompts para asistentes de desarrollo
- Configurable en `settings.toml` con fallback a valor por defecto

### 5. Voces y proveedores de TTS
- Usuario debe poder **cambiar voz desde la UI**
- Múltiples voces disponibles (rioplatense, español neutro, etc.)
- Opción de cambiar proveedor de TTS (edge-tts, coqui-tts)
- La UI actuará como panel de configuración + visualización

### 6. Orden de implementación
1. **Primero:** Implementar todos los adapters (LLM, STT, TTS, VAD)
2. **Segundo:** Montar la UI Streamlit completa
3. **Siempre:** Full test coverage con pytest

---

## Arquitectura Detallada

### Adapters a implementar:

#### 1. LLM Adapter - OpenAI (`infrastructure/llm/openai_llm.py`)
```python
class OpenAILLM(LLMProvider):
    - Usa openai>=1.0
    - Implementa generate() y generate_stream()
    - list_available_models() con lista de modelos OpenAI
    
    Config: llm.provider = "openai", llm.model, llm.api_key
```

#### 2. LLM Adapter - Ollama (`infrastructure/llm/ollama_llm.py`)
```python
class OllamaLLM(LLMProvider):
    - Usa ollama python client
    - Compatible con modelos locales (llama3.1, etc.)
    - list_available_models() hace request a localhost:11434
    
    Config: llm.provider = "ollama", llm.model = "llama3.1"
```

#### 3. LLM Adapter - Groq (`infrastructure/llm/groq_llm.py`)
```python
class GroqLLM(LLMProvider):
    - Usa groq python client
    - Compatible con modelos de Groq (fast inference)
    
    Config: llm.provider = "groq", llm.api_key
```

#### 4. STT Adapter - faster-whisper (`infrastructure/stt/faster_whisper_adapter.py`)
```python
class FasterWhisperSTT(SpeechToTextProvider):
    - Usa faster-whisper + torch
    - Modelos: tiny, base, small, medium, large
    - Transcribe audio PCM (16kHz mono) a texto
    
    Config: stt.provider = "faster_whisper", stt.model
```

#### 5. TTS Adapter - edge-tts (`infrastructure/tts/edge_tts_adapter.py`)
```python
class EdgeTTSTextToSpeech(TextToSpeechProvider):
    - Usa edge-tts (gratuito, voces de Microsoft)
    - Múltiples voces disponibles por idioma
    - Convierte texto → PCM audio bytes
    
    Config: tts.provider = "edge_tts", tts.voice
```

#### 6. TTS Adapter - Coqui-TTS (`infrastructure/tts/coqui_tts_adapter.py`)
```python
class CoquiTTSTextToSpeech(TextToSpeechProvider):
    - Usa coqui-tts (TTS local más pesado pero potente)
    - Voces locales, sin API externa
    
    Config: tts.provider = "coqui_tts", tts.model_name
```

#### 7. VAD Adapter - WebRTC (`infrastructure/vad/webrtc_vad_adapter.py`)
```python
class WebRTCVAD(VoiceActivityDetector):
    - Usa webrtcvad + pyaudio para captura de micrófono
    - Detecta inicio/fin de habla
    - silence_threshold configurable (default 1.5s)
    
Config: vad.provider = "webrtcvad", vad.silence_threshold_ms
```

### Streamlit UI (`adapters/streamlit_components/app.py`)

La UI contendrá:

```python
# Layout principal:
┌─────────────────────────────────────────────┐
│  fluent-speak - Asistente de Programación    │
├──────────────────┬──────────────────────────┤
│   PANEL LATERAL  │    ÁREA PRINCIPAL        │
│                  │                           │
│ ⚙️ Configuración:│ 🎙️ Estado: [Grabando]    │
│                  │                           │
│ Proveedor LLM:   ├──────────────────────────┤
│ [OpenAI ▼]       │ 💬 Historial de          │
│                  │   Conversación:           │
│ Modelo LLM:      │   ┌─────────────────┐    │
│ [gpt-4 ▼]        │   │ User: Hola...   │    │
│                  │   │ Assistant: ...    │    │
│ API Key:         │   │ [scrollable area] │    │
│ [••••••••]       │   └─────────────────┘    │
│                  │                           │
│ Proveedor STT:    ├──────────────────────────┤
│ [faster-whisper ▼]│ 🔊 Audio de respuesta:    │
│                  │   <audio autoplay />       │
│ Modelo STT:       │                           │
│ [base ▼]         ├──────────────────────────┤
│                  │ 📊 Métricas:              │
│ Proveedor TTS:    │   Mensajes: 12            │
│ [edge-tts ▼]      │   Tiempo activo: 5:23     │
│                  │   Tokens usados: ~1.2k      │
│ Voz TTS:          │                           │
│ [🎵 Seleccionar ▼] ├──────────────────────────┤
│                  │ 🔄 Controles:              │
│ Umbral silencio:  │   [Ctrl+Space para activar]│
│ [1500ms ▼]       │                           │
│                  │ 💾 Exportar a Cline:       │
│ System prompt:   │   [Copiar] [Descargar]    │
│ [textarea]       │                           │
└──────────────────┴──────────────────────────┘
```

#### Funcionalidades de la UI:
- **Configuración en vivo:** Cambiar proveedores, modelos, voces sin reiniciar
- **Historial de conversación:** Con scroll y marcas de tiempo
- **Reproductor de audio HTML5:** Para escuchar respuestas TTS
- **Métricas:** Contador de mensajes, tokens estimados, tiempo de sesión
- **Exportar a Cline:** Copiar contexto completo del proyecto al portapapeles o descargar como archivo
- **Selección de voz TTS:** Dropdown con voces disponibles (filtradas por idioma)
- **Toggle grabación:** Visual + indicador de estado (listo/grabando/procesando/hablando)

---

## Estructura de Tests

### Tests Unitarios (`tests/unit/`)

```
tests/unit/
├── test_domain/
│   ├── test_conversation.py       # Conversation lifecycle
│   ├── test_message.py            # Message creation, serialization
│   └── test_conversation_service.py  # Service operations
├── test_adapters/
│   ├── test_openai_llm.py         # LLM adapter tests (mocked API calls)
│   ├── test_ollama_llm.py
│   ├── test_faster_whisper_stt.py # Mock audio input/output
│   └── test_edge_tts.py           # Mock TTS output
├── test_shared/
│   └── test_audio_utils.py        # PCM→WAV, chunk splitting
└── test_integration/
    ├── test_conversation_flow.py  # Full conversation lifecycle
    └── test_adapter_integration.py # Adapter + service integration
```

### Test strategy:
- **Mock todos los adapters externos** (usar `unittest.mock`)
- **Test de integración** con mocks pero verificando el flujo completo
- **Fixtures** con audio simulado para STT tests
- **Parametrized tests** para probar diferentes proveedores
- **pytest** con coverage plugin → `pytest --cov=src/fluent_speak --cov-report=html`

---

## Estado Actual de Implementación

### ✅ Fase 1: Adapters Core - COMPLETADA

| Adapter | Archivo | Estado | Descripción |
|---------|---------|--------|-------------|
| OpenAI LLM | `infrastructure/llm/openai_llm.py` | ✅ Completado | LLMProvider con OpenAI API (generate + generate_stream) |
| Ollama LLM | `infrastructure/llm/ollama_llm.py` | ✅ Completado | LLMProvider local con Ollama API (generate + generate_stream) |
| Groq LLM | `infrastructure/llm/groq_llm.py` | ✅ Completado | LLMProvider con Groq API fast inference (generate + generate_stream) |
| faster-whisper STT | `infrastructure/stt/faster_whisper_stt.py` | ✅ Completado | SpeechRecognitionProvider con whisper.cpp C-engine |
| edge-tts TTS | `infrastructure/tts/edge_tts_voice.py` | ✅ Completado | TextToSpeechProvider con voces neuronales de Microsoft |
| Coqui-TTS | `infrastructure/tts/coqui_voice.py` | ✅ Completado | TextToSpeechProvider local con voice cloning |
| WebRTC VAD | `infrastructure/vad/webrtc_vad.py` | 📋 En plan | VoiceActivityDetector para detección de inicio/fin de habla |

### 🔄 Pendiente
- [ ] WebRTC VAD adapter (`infrastructure/vad/webrtc_vad.py`)
- [ ] Tests unitarios (`tests/unit/`)
- [ ] Tests de integración (`tests/integration/`)
- [ ] Streamlit UI (`adapters/streamlit_components/app.py`)
- [ ] Composition root + CLI entry point
- [ ] Documentación final

### Fase 2: Tests
5. Tests unitarios para cada adapter
6. Tests de integración
7. Configurar CI-ready test suite con coverage ≥ 90%

### Fase 3: Streamlit UI
8. Base app con configuración en vivo
9. Historial + métricas
10. Audio playback + export a Cline

### Fase 4: Integración final
11. Composition root que conecte todo
12. CLI entry point
13. Documentación actualizada

### Fase 2: Tests
5. Tests unitarios para cada adapter
6. Tests de integración
7. Configurar CI-ready test suite con coverage ≥ 90%

### Fase 3: Streamlit UI
8. Base app con configuración en vivo
9. Historial + métricas
10. Audio playback + export a Cline

### Fase 4: Integración final
11. Composition root que conecte todo
12. CLI entry point
13. Documentación actualizada

---

## Configuración de settings.toml (ejemplo final)

```toml
[llm]
provider = "openai"          # "openai", "ollama", "groq"
model = "gpt-4o"             # depende del provider
api_key = ""                 # tu API key

stt_model = "base"           # usado por defecto si stt.provider lo requiere
tts_voice = "es-MX-FernandoNeural"  # voz default de TTS
vad_silence_threshold_ms = 1500

system_prompt = """Eres un asistente de programación experto. 
Tu rol es ayudar al usuario a escribir código, depurar, diseñar arquitectura.
Si el usuario pide generar o modificar código, responde con el código completo 
y las instrucciones precisas para implementarlo. Usa markdown para formatear código."""

[keyboard]
toggle_key = "ctrl_space"    # Tecla de activación (Ctrl+Space)