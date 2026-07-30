"""Streamlit UI - Interfaz conversacional con voz.

Interactua con el asistente de programacion usando voz:
- Boton para iniciar/detener la grabacion
- VAD detecta inicio/fin de voz automaticamente desde el microfono
- Tras silencio -> STT transcribe -> LLM genera respuesta -> TTS sintetiza
- Historial visible en tiempo real

Ejecucion: streamlit run src/fluent_speak/adapters/streamlit_components/app.py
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

from fluent_speak.adapters.streamlit_components.volume_meter import render_volume_meter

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
    """Representa un mensaje en la conversacion."""
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: datetime

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }


# ─── Gestion de providers ──────────────────────────────────────────

def create_llm_provider(cfg: dict) -> LLMProvider:
    """Crea el proveedor LLM basado en la configuracion."""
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
    """Crea el proveedor STT basado en la configuracion."""
    config = FasterWhisperConfig(model=cfg["stt"].get("model", "base"))
    return FasterWhisperSTT(config=config)


def create_tts_provider(cfg: dict) -> TextToSpeechProvider:
    """Crea el proveedor TTS basado en la configuracion."""
    voice_id = cfg["tts"].get("voice", "es-ES-AlvaroNeural")
    config = EdgeTTSConfig(voice=voice_id)
    return EdgeTTSSynthesizer(config=config)


def create_vad_detector(cfg: dict) -> VoiceActivityDetector:
    """Crea el detector VAD basado en la configuracion."""
    vad = WebRTCVAD()
    vad.set_level(cfg["vad"].get("sensitivity", 2))
    return vad


# ─── Estado de la app (Streamlit session state) ──────────────────────

@dataclass
class AppState:
    """Estado global de la aplicacion."""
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


# ─── Configuracion lateral ──────────────────────────────────────────

def render_sidebar() -> dict:
    """Renderiza el panel lateral de configuracion."""
    with st.sidebar:
        st.title("Configuracion")

        # Seccion: Provider LLM
        st.header("LLM Provider")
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

        # Seccion: STT Provider
        st.header("Speech-to-Text")
        stt_provider = st.selectbox(
            "Proveedor",
            options=["faster_whisper"],
            index=0,
        )
        st_model = st.text_input("Modelo", value="base", placeholder="tiny/base/small/medium/large")

        # Seccion: TTS Provider
        st.header("Text-to-Speech")
        tts_provider = st.selectbox(
            "Proveedor",
            options=["edge_tts", "coqui_tts"],
            index=0,
        )
        tts_voice = st.text_input("Voz", value="es-ES-AlvaroNeural", placeholder="es-ES-AlvaroNeural")

        # Seccion: VAD Settings
        st.header("Deteccion de voz")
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

        # Boton para iniciar nueva conversacion
        st.divider()
        if st.button("Nueva conversacion", type="primary"):
            st.session_state.messages = []
            st.session_state.conversation_id = str(uuid.uuid4())[:8]
            st.rerun()

        return {
            "llm": {"provider": llm_provider, "model": llm_model, "api_key": api_key, "ollama_url": ollama_url},
            "stt": {"provider": stt_provider, "model": st_model},
            "tts": {"provider": tts_provider, "voice": tts_voice},
            "vad": {"sensitivity": sensitivity, "silence_threshold_ms": silence_threshold},
        }


# ─── Panel principal: Historial de conversacion ──────────────────────

def render_conversation(messages: list[Message]):
    """Renderiza el historial de conversacion en el panel principal."""
    st.header(f"Conversacion — {st.session_state.conversation_id}")

    if not messages:
        st.info("Presiona el boton de grabacion para iniciar la conversacion.")
        return

    # Mostrar mensajes con iconos segun el role
    for msg in messages:
        icon = {"user": "👤", "assistant": "🤖", "system": "⚙️"}.get(msg.role, "💬")

        with st.chat_message(msg.role):
            st.markdown(msg.content)


# ─── Panel de control de grabacion ──────────────────────────────────

def render_recording_control(app_state: AppState):
    """Renderiza el boton principal de grabacion y controles.

    Returns:
        tuple: (is_started, is_recording)
    """
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        # Volumen del micofono en tiempo real
        render_volume_meter(app_state.is_listening)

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

        # Boton principal de grabacion
        if not app_state.is_listening:
            button = st.button(
                "Iniciar conversacion (F9)",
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
                "Detener conversacion (F9)",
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
    with st.expander("Info"):
        st.write(f"**Mensajes:** {len(app_state.messages)}")
        if app_state.messages:
            last = app_state.messages[-1]
            st.write(f"**Ultimo mensaje:** [{last.role}] {last.content[:50]}...")

    return (app_state.is_listening, app_state.status == ConversationStatus.RECORDING)


# ─── Procesamiento de audio en segundo plano ──────────────────────

async def process_with_llm(
    messages: list[Message],
    llm_provider: LLMProvider,
    model: str | None = None,
) -> str:
    """Envia los mensajes al LLM y retorna la respuesta."""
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
    """Procesa la conversacion completa: STT -> LLM -> TTS (version asiincrona)."""
    try:
        # 1. Crear providers
        llm_provider = create_llm_provider(config)
        stt_provider = create_stt_provider(config)
        tts_provider = create_tts_provider(config)

        app_state.status = ConversationStatus.PROCESSING
        app_state.save_to_session_state()
        st.info("Habla al microfono. Cuando termines, presiona 'Detener grabacion'.")

        # Usar el componente de entrada de audio nativo de Streamlit
        audio_bytes = st.audio_input("Grabacion de voz")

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
                        st.success("Respuesta generada y sintetizada")
                    else:
                        st.warning("No se pudo sintetizar el audio de respuesta")
                else:
                    st.warning("No se detecto texto en el audio grabado")

            finally:
                os.unlink(tmp_path)

        else:
            st.info("Esperando audio... presiona 'Detener grabacion' para enviar.")

    except Exception as e:
        logger.error(f"Error en procesamiento de conversacion: {e}", exc_info=True)
        st.error(f"Error: {str(e)}")
    finally:
        app_state.status = ConversationStatus.IDLE
        app_state.save_to_session_state()


# ─── App principal ──────────────────────────────────────────────────

def main():
    """Entry point de la aplicacion Streamlit."""
    st.set_page_config(
        page_title="fluent-speak — Programa con la voz",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("🎙️ fluent-speak")
    st.caption("Asistente de programacion conversacional — habla y recibe respuestas en voz")

    # Renderizar sidebar con configuracion
    config = render_sidebar()

    # Cargar estado actual
    app_state = AppState.from_session_state()

    # Renderizar conversacion
    render_conversation(app_state.messages)

    # Renderizar controles de grabacion
    is_started, is_recording = render_recording_control(app_state)

    if is_started and not is_recording:
        # Procesar la conversacion completa (async)
        asyncio.run(process_conversation_async(config, app_state))
    elif is_started:
        st.info("Grabando... habla al microfono")

    # Mostrar audio de respuesta si existe
    if "last_audio" in st.session_state and st.session_state.last_audio:
        st.audio(st.session_state.last_audio, format="audio/wav")


if __name__ == "__main__":
    main()
