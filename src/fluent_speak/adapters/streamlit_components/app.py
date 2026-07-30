<<<<<<< HEAD
"""Streamlit UI - Interfaz conversacional con voz.

Interactua con el asistente de programacion usando voz:
- Boton para iniciar/detener la grabacion
- VAD detecta inicio/fin de voz automaticamente desde el microfono
- Tras silencio -> STT transcribe -> LLM genera respuesta -> TTS sintetiza
- Historial visible en tiempo real

Ejecucion: streamlit run src/fluent_speak/adapters/streamlit_components/app.py
=======
"""Streamlit UI — Interfaz conversacional con voz.

Interactúa con el asistente de programación usando voz:
- Botón para iniciar/detener la grabación
- VAD detecta inicio/fin de voz automáticamente desde el micrófono
- Tras silencio → STT transcribe → LLM genera respuesta → TTS sintetiza
- Historial visible en tiempo real

Ejecución: streamlit run src/fluent_speak/adapters/streamlit_components/app.py
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import streamlit as st
import numpy as np

<<<<<<< HEAD
from fluent_speak.adapters.streamlit_components.volume_meter import render_volume_meter
=======
from .volume_meter import render_volume_meter
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91

# Configurar logging
logger = logging.getLogger(__name__)

# Agregar el directorio del proyecto al sys.path
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# Importar los ports y adapters del dominio
from fluent_speak.domain.port.llm_port import LLMProvider, Message as DomainMessage
from fluent_speak.domain.port.stt_port import SpeechToTextProvider
from fluent_speak.domain.port.tts_port import TextToSpeechProvider
from fluent_speak.domain.port.vad_port import VoiceActivityDetector
from fluent_speak.infrastructure.llm.ollama_llm import OllamaLLM, OllamaConfig
from fluent_speak.infrastructure.llm.openai_llm import OpenAILLM, OpenAIConfig
from fluent_speak.infrastructure.llm.groq_llm import GroqLLM, GroqConfig
from fluent_speak.infrastructure.stt.faster_whisper_stt import FasterWhisperSTT, FasterWhisperConfig
from fluent_speak.infrastructure.tts.edge_tts_voice import EdgeTTSSynthesizer, EdgeTTSConfig
from fluent_speak.infrastructure.vad.webrtc_vad import WebRTCVAD

# ─── Enums y Modelos ───────────────────────────────────────────────

class ConversationStatus(str, Enum):
    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"
    SPEAKING = "speaking"


@dataclass
class Message:
<<<<<<< HEAD
    """Representa un mensaje en la conversacion."""
=======
    """Representa un mensaje en la conversación."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: datetime

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }


<<<<<<< HEAD
# ─── Gestion de providers ──────────────────────────────────────────

def create_llm_provider(cfg: dict) -> LLMProvider:
    """Crea el proveedor LLM basado en la configuracion."""
=======
# ─── Gestión de providers ──────────────────────────────────────────

def create_llm_provider(cfg: dict) -> LLMProvider:
    """Crea el proveedor LLM basado en la configuración."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    provider = cfg["llm"]["provider"]
    if provider == "openai":
        config = OpenAIConfig(
            api_key=cfg["llm"].get("api_key", ""),
            model=cfg["llm"].get("model", "gpt-4o"),
        )
        return OpenAILLM(config=config)
    elif provider == "ollama":
        config = OllamaConfig(
            host=cfg["llm"].get("ollama_url", "http://localhost:11434"),
            model=cfg["llm"].get("model", "llama3.1"),
        )
        return OllamaLLM(config=config)
    elif provider == "groq":
        config = GroqConfig(
            api_key=cfg["llm"].get("api_key", ""),
            model=cfg["llm"].get("model", "llama-3.3-70b-versatile"),
        )
        return GroqLLM(config=config)
    else:
        raise ValueError(f"Proveedor LLM no soportado: {provider}")


def create_stt_provider(cfg: dict) -> SpeechToTextProvider:
<<<<<<< HEAD
    """Crea el proveedor STT basado en la configuracion."""
=======
    """Crea el proveedor STT basado en la configuración."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    config = FasterWhisperConfig(model=cfg["stt"].get("model", "base"))
    return FasterWhisperSTT(config=config)


def create_tts_provider(cfg: dict) -> TextToSpeechProvider:
<<<<<<< HEAD
    """Crea el proveedor TTS basado en la configuracion."""
=======
    """Crea el proveedor TTS basado en la configuración."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    voice_id = cfg["tts"].get("voice", "es-ES-AlvaroNeural")
    config = EdgeTTSConfig(voice=voice_id)
    return EdgeTTSSynthesizer(config=config)


def create_vad_detector(cfg: dict) -> VoiceActivityDetector:
<<<<<<< HEAD
    """Crea el detector VAD basado en la configuracion."""
=======
    """Crea el detector VAD basado en la configuración."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    vad = WebRTCVAD()
    vad.set_level(cfg["vad"].get("sensitivity", 2))
    return vad


# ─── Estado de la app (Streamlit session state) ──────────────────────

@dataclass
class AppState:
<<<<<<< HEAD
    """Estado global de la aplicacion."""
=======
    """Estado global de la aplicación."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    conversation_id: str
    messages: list[Message]
    status: ConversationStatus = ConversationStatus.IDLE
    is_listening: bool = False
    audio_config: dict = None  # type: ignore[assignment]

    @classmethod
    def from_session_state(cls) -> cls:
        """Crea el estado desde session_state de Streamlit."""
        if "conversation_id" not in st.session_state:
            st.session_state.conversation_id = str(uuid.uuid4())[:8]
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "status" not in st.session_state:
            st.session_state.status = ConversationStatus.IDLE.value
        if "is_listening" not in st.session_state:
            st.session_state.is_listening = False
        if "audio_config" not in st.session_state:
            st.session_state.audio_config = {
                "provider": "webrtcvad",
                "sensitivity": 2,
                "silence_threshold_ms": 1500,
            }
        return cls(
            conversation_id=st.session_state.conversation_id,
            messages=[
                Message(m["role"], m["content"], datetime.fromisoformat(m["timestamp"]))
                for m in st.session_state.messages
            ],
            status=ConversationStatus(st.session_state.status),
            is_listening=st.session_state.is_listening,
            audio_config=st.session_state.audio_config,
        )

    def save_to_session_state(self) -> None:
        """Guarda el estado en session_state de Streamlit."""
        st.session_state.conversation_id = self.conversation_id
        st.session_state.messages = [m.to_dict() for m in self.messages]
        st.session_state.status = self.status.value
        st.session_state.is_listening = self.is_listening
        st.session_state.audio_config = self.audio_config


<<<<<<< HEAD
# ─── Configuracion lateral ──────────────────────────────────────────

def render_sidebar() -> dict:
    """Renderiza el panel lateral de configuracion."""
    with st.sidebar:
        st.title("Configuracion")

        # Seccion: Provider LLM
        st.header("LLM Provider")
=======
# ─── Configuración lateral ──────────────────────────────────────────

def render_sidebar() -> dict:
    """Renderiza el panel lateral de configuración."""
    with st.sidebar:
        st.title("⚙️ Configuración")

        # Sección: Provider LLM
        st.header("🤖 LLM Provider")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
        llm_provider = st.selectbox(
            "Proveedor",
            options=["openai", "ollama", "groq"],
            index=1,  # ollama por defecto
            help="Proveedor de inteligencia artificial para generar respuestas."
        )

        llm_model = ""
        api_key = ""
        ollama_url = ""
        if llm_provider == "openai":
            llm_model = st.text_input("Modelo", value="gpt-4o", placeholder="gpt-4o")
            api_key = st.text_input("API Key", type="password", placeholder="sk-...")
        elif llm_provider == "ollama":
            llm_model = st.text_input("Modelo", value="llama3.1", placeholder="llama3.1")
            ollama_url = st.text_input(
                "URL de Ollama",
                value="http://localhost:11434",
                placeholder="http://localhost:11434"
            )
        elif llm_provider == "groq":
            llm_model = st.text_input("Modelo", value="llama-3.3-70b-versatile", placeholder="llama-3.3-70b-versatile")
            api_key = st.text_input("API Key", type="password", placeholder="gsk-...")

<<<<<<< HEAD
        # Seccion: STT Provider
        st.header("Speech-to-Text")
=======
        # Sección: STT Provider
        st.header("🎤 Speech-to-Text")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
        stt_provider = st.selectbox(
            "Proveedor",
            options=["faster_whisper"],
            index=0,
        )
        st_model = st.text_input("Modelo", value="base", placeholder="tiny/base/small/medium/large")

<<<<<<< HEAD
        # Seccion: TTS Provider
        st.header("Text-to-Speech")
=======
        # Sección: TTS Provider
        st.header("🔊 Text-to-Speech")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
        tts_provider = st.selectbox(
            "Proveedor",
            options=["edge_tts", "coqui_tts"],
            index=0,
        )
        tts_voice = st.text_input("Voz", value="es-ES-AlvaroNeural", placeholder="es-ES-AlvaroNeural")

<<<<<<< HEAD
        # Seccion: VAD Settings
        st.header("Deteccion de voz")
=======
        # Sección: VAD Settings
        st.header("🗣️ Detección de voz")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
        sensitivity = st.slider(
            "Sensibilidad (0-3)",
            min_value=0, max_value=3, value=2,
            help="0=muy sensible, 3=poco sensible. 2 recomendado para habla normal."
        )
        silence_threshold = st.slider(
            "Umbral de silencio (ms)",
            min_value=500, max_value=3000, value=1500, step=100,
            help="Segundos de silencio antes de enviar el mensaje."
        )

<<<<<<< HEAD
        # Boton para iniciar nueva conversacion
        st.divider()
        if st.button("Nueva conversacion", type="primary"):
=======
        # Botón para iniciar nueva conversación
        st.divider()
        if st.button("🗑️ Nueva conversación", type="primary"):
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
            st.session_state.messages = []
            st.session_state.conversation_id = str(uuid.uuid4())[:8]
            st.rerun()

        return {
            "llm": {"provider": llm_provider, "model": llm_model, "api_key": api_key, "ollama_url": ollama_url},
            "stt": {"provider": stt_provider, "model": st_model},
            "tts": {"provider": tts_provider, "voice": tts_voice},
            "vad": {"sensitivity": sensitivity, "silence_threshold_ms": silence_threshold},
        }


<<<<<<< HEAD
# ─── Panel principal: Historial de conversacion ──────────────────────

def render_conversation(messages: list[Message]):
    """Renderiza el historial de conversacion en el panel principal."""
    st.header(f"Conversacion — {st.session_state.conversation_id}")

    if not messages:
        st.info("Presiona el boton de grabacion para iniciar la conversacion.")
        return

    # Mostrar mensajes con iconos segun el role
=======
# ─── Panel principal: Historial de conversación ──────────────────────

def render_conversation(messages: list[Message]):
    """Renderiza el historial de conversación en el panel principal."""
    st.header(f"💬 Conversación — {st.session_state.conversation_id}")

    if not messages:
        st.info("Presiona el botón de grabación para iniciar la conversación.")
        return

    # Mostrar mensajes con iconos según el role
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    for msg in messages:
        icon = {"user": "👤", "assistant": "🤖", "system": "⚙️"}.get(msg.role, "💬")

        with st.chat_message(msg.role):
            st.markdown(msg.content)


<<<<<<< HEAD
# ─── Panel de control de grabacion ──────────────────────────────────

def render_recording_control(app_state: AppState):
    """Renderiza el boton principal de grabacion y controles.
=======
# ─── Panel de control de grabación ──────────────────────────────────

def render_recording_control(app_state: AppState):
    """Renderiza el botón principal de grabación y controles.
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91

    Returns:
        tuple: (is_started, is_recording)
    """
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
<<<<<<< HEAD
        # Volumen del micofono en tiempo real
        render_volume_meter(app_state.is_listening)

=======
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
        # Mostrar estado actual
        status_icons = {
            ConversationStatus.IDLE: "⏸️",
            ConversationStatus.RECORDING: "🔴",
            ConversationStatus.PROCESSING: "🔄",
            ConversationStatus.SPEAKING: "🔊",
        }

        st.markdown(
            f"""
            <div style='text-align: center; margin-top: 20px;'>
                <h3>{status_icons[app_state.status]} Estado: {app_state.status.value.upper()}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

<<<<<<< HEAD
        # Boton principal de grabacion
        if not app_state.is_listening:
            button = st.button(
                "Iniciar conversacion (F9)",
=======
        # Botón principal de grabación
        if not app_state.is_listening:
            button = st.button(
                "🎙️ Iniciar conversación (F9)",
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
                type="primary",
                use_container_width=True,
                key="start_btn",
            )
            if button:
                app_state.is_listening = True
                app_state.status = ConversationStatus.RECORDING
                app_state.save_to_session_state()
                st.rerun()
        else:
            button = st.button(
<<<<<<< HEAD
                "Detener conversacion (F9)",
=======
                "⏹️ Detener conversación (F9)",
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
                type="secondary",
                use_container_width=True,
                key="stop_btn",
            )
            if button:
                app_state.is_listening = False
                app_state.status = ConversationStatus.IDLE
                app_state.save_to_session_state()
                st.rerun()

    # Mostrar info del historial
<<<<<<< HEAD
    with st.expander("Info"):
        st.write(f"**Mensajes:** {len(app_state.messages)}")
        if app_state.messages:
            last = app_state.messages[-1]
            st.write(f"**Ultimo mensaje:** [{last.role}] {last.content[:50]}...")
=======
    with st.expander("📊 Info"):
        st.write(f"**Mensajes:** {len(app_state.messages)}")
        if app_state.messages:
            last = app_state.messages[-1]
            st.write(f"**Último mensaje:** [{last.role}] {last.content[:50]}...")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91

    return (app_state.is_listening, app_state.status == ConversationStatus.RECORDING)


# ─── Procesamiento de audio en segundo plano ──────────────────────

async def process_with_llm(
    messages: list[Message],
    llm_provider: LLMProvider,
    model: str | None = None,
) -> str:
<<<<<<< HEAD
    """Envia los mensajes al LLM y retorna la respuesta."""
=======
    """Envía los mensajes al LLM y retorna la respuesta."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    domain_messages = [
        DomainMessage(role=m.role, content=m.content, timestamp=m.timestamp)
        for m in messages
    ]
    response = await llm_provider.generate(domain_messages, model=model)
    return response


async def synthesize_tts(
    tts_provider: TextToSpeechProvider,
    text: str,
) -> bytes:
    """Sintetiza texto a audio usando el provider TTS."""
    result = await tts_provider.synthesize(text)
    # Result puede ser SynthesisResult con .audio_data o directamente bytes
    if hasattr(result, "audio_data"):
        return result.audio_data
    return result


async def process_conversation_async(
    config: dict,
    app_state: AppState,
):
<<<<<<< HEAD
    """Procesa la conversacion completa: STT -> LLM -> TTS (version asiincrona)."""
=======
    """Procesa la conversación completa: STT → LLM → TTS (versión asíncrona)."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    try:
        # 1. Crear providers
        llm_provider = create_llm_provider(config)
        stt_provider = create_stt_provider(config)
        tts_provider = create_tts_provider(config)

        app_state.status = ConversationStatus.PROCESSING
        app_state.save_to_session_state()
<<<<<<< HEAD
        st.info("Habla al microfono. Cuando termines, presiona 'Detener grabacion'.")

        # Usar el componente de entrada de audio nativo de Streamlit
        audio_bytes = st.audio_input("Grabacion de voz")
=======
        st.info("🎤 Habla al micrófono. Cuando termines, presiona 'Detener grabación'.")

        # Usar el componente de entrada de audio nativo de Streamlit
        audio_bytes = st.audio_input("Grabación de voz")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91

        if audio_bytes and len(audio_bytes) > 0:
            # Guardar temporalmente para procesar con faster-whisper
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            try:
                # Leer y transcribir
                with open(tmp_path, "rb") as f:
                    raw_audio = f.read()

                # STT: transcribir audio (retorna Transcript.text)
                transcript = await stt_provider.transcribe(raw_audio)
                text = transcript.text if hasattr(transcript, 'text') else str(transcript)

                if text.strip():
                    # Agregar mensaje del usuario
                    user_msg = Message(
                        role="user",
                        content=text,
                        timestamp=datetime.now(),
                    )
                    app_state.messages.append(user_msg)
                    app_state.save_to_session_state()

                    # LLM: generar respuesta
                    model = config["llm"].get("model") or None
                    response = await process_with_llm(app_state.messages, llm_provider, model)

                    assistant_msg = Message(
                        role="assistant",
                        content=response,
                        timestamp=datetime.now(),
                    )
                    app_state.messages.append(assistant_msg)
                    app_state.save_to_session_state()

                    # TTS: sintetizar respuesta
                    app_state.status = ConversationStatus.SPEAKING
                    app_state.save_to_session_state()

                    audio_output = await synthesize_tts(tts_provider, response)

                    if audio_output and len(audio_output) > 0:
                        st.session_state["last_audio"] = audio_output
<<<<<<< HEAD
                        st.success("Respuesta generada y sintetizada")
                    else:
                        st.warning("No se pudo sintetizar el audio de respuesta")
                else:
                    st.warning("No se detecto texto en el audio grabado")
=======
                        st.success("✅ Respuesta generada y sintetizada")
                    else:
                        st.warning("⚠️ No se pudo sintetizar el audio de respuesta")
                else:
                    st.warning("⚠️ No se detectó texto en el audio grabado")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91

            finally:
                os.unlink(tmp_path)

        else:
<<<<<<< HEAD
            st.info("Esperando audio... presiona 'Detener grabacion' para enviar.")

    except Exception as e:
        logger.error(f"Error en procesamiento de conversacion: {e}", exc_info=True)
        st.error(f"Error: {str(e)}")
=======
            st.info("🎤 Esperando audio... presiona 'Detener grabación' para enviar.")

    except Exception as e:
        logger.error(f"Error en procesamiento de conversación: {e}", exc_info=True)
        st.error(f"❌ Error: {str(e)}")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    finally:
        app_state.status = ConversationStatus.IDLE
        app_state.save_to_session_state()


# ─── App principal ──────────────────────────────────────────────────

def main():
<<<<<<< HEAD
    """Entry point de la aplicacion Streamlit."""
=======
    """Entry point de la aplicación Streamlit."""
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    st.set_page_config(
        page_title="fluent-speak — Programa con la voz",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("🎙️ fluent-speak")
<<<<<<< HEAD
    st.caption("Asistente de programacion conversacional — habla y recibe respuestas en voz")

    # Renderizar sidebar con configuracion
=======
    st.caption("Asistente de programación conversacional — habla y recibe respuestas en voz")

    # Renderizar sidebar con configuración
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91
    config = render_sidebar()

    # Cargar estado actual
    app_state = AppState.from_session_state()

<<<<<<< HEAD
    # Renderizar conversacion
    render_conversation(app_state.messages)

    # Renderizar controles de grabacion
    is_started, is_recording = render_recording_control(app_state)

    if is_started and not is_recording:
        # Procesar la conversacion completa (async)
        asyncio.run(process_conversation_async(config, app_state))
    elif is_started:
        st.info("Grabando... habla al microfono")
=======
    # Renderizar conversación
    render_conversation(app_state.messages)

    # Renderizar controles de grabación
    is_started, is_recording = render_recording_control(app_state)

    if is_started and not is_recording:
        # Procesar la conversación completa (async)
        asyncio.run(process_conversation_async(config, app_state))
    elif is_started:
        st.info("🎤 Grabando... habla al micrófono")
>>>>>>> 0aeb46385c3c6c6d735eff5dc7f19178b2bdad91

    # Mostrar audio de respuesta si existe
    if "last_audio" in st.session_state and st.session_state.last_audio:
        st.audio(st.session_state.last_audio, format="audio/wav")


if __name__ == "__main__":
    main()
