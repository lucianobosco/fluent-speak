"""Streamlit UI — Interfaz conversacional con voz.

Interactúa con el asistente de programación usando voz:
- Botón para iniciar/detener la grabación
- Grabas desde el navegador → STT transcribe → LLM responde → TTS sintetiza
- Historial visible en tiempo real

Ejecución: streamlit run src/fluent_speak/adapters/streamlit_components/app.py
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace

import streamlit as st

from fluent_speak.adapters.streamlit_components.volume_meter import render_volume_meter
from fluent_speak.application.providers import Providers
from fluent_speak.application.voice_turn import DEFAULT_SYSTEM_PROMPT, run_voice_turn
from fluent_speak.domain.model.conversation import Conversation, ConversationStatus
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.kernel.settings import Settings, load_settings
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

STATUS_ICONS = {
    ConversationStatus.IDLE: "⏸️",
    ConversationStatus.RECORDING: "🔴",
    ConversationStatus.PROCESSING: "🔄",
    ConversationStatus.SPEAKING: "🔊",
}

_service = ConversationService()


def _index_of(options: list[str], value: str, fallback: int = 0) -> int:
    """Posición de `value` en el desplegable, o `fallback` si no está en la lista."""
    return options.index(value) if value in options else fallback


# ─── Estado de la app (Streamlit session state) ──────────────────────


def get_conversation() -> Conversation:
    """Devuelve la conversación actual, creándola en la primera ejecución."""
    if "conversation" not in st.session_state:
        st.session_state.conversation = _service.create_conversation(DEFAULT_SYSTEM_PROMPT)
    return st.session_state.conversation


def reset_conversation() -> None:
    """Descarta la conversación actual y empieza una nueva."""
    st.session_state.conversation = _service.create_conversation(DEFAULT_SYSTEM_PROMPT)
    st.session_state.pop("last_audio", None)
    st.session_state.pop("last_audio_digest", None)


# ─── Configuración lateral ──────────────────────────────────────────


def render_sidebar(defaults: Settings) -> Settings:
    """Renderiza el panel lateral y devuelve la configuración efectiva."""
    with st.sidebar:
        st.title("⚙️ Configuración")

        # Sección: Provider LLM
        st.header("🤖 LLM Provider")
        providers = ["openai", "ollama", "groq"]
        llm_provider = st.selectbox(
            "Proveedor",
            options=providers,
            index=_index_of(providers, defaults.llm.provider, fallback=1),
            help="Proveedor de inteligencia artificial para generar respuestas.",
        )

        llm = replace(defaults.llm, provider=llm_provider)
        if llm_provider == "openai":
            llm.model = st.text_input("Modelo", value=defaults.llm.model or "gpt-4o")
            llm.api_key = st.text_input(
                "API Key", type="password", value=defaults.llm.api_key, placeholder="sk-..."
            )
        elif llm_provider == "ollama":
            llm.model = st.text_input("Modelo", value=defaults.llm.model or "llama3.1")
            llm.host = st.text_input("URL de Ollama", value=defaults.llm.host)
        else:
            llm.model = st.text_input(
                "Modelo", value=defaults.llm.model or "llama-3.3-70b-versatile"
            )
            llm.api_key = st.text_input(
                "API Key", type="password", value=defaults.llm.api_key, placeholder="gsk_..."
            )

        # Sección: STT Provider
        st.header("🎤 Speech-to-Text")
        st.selectbox("Proveedor", options=["faster_whisper"], index=0, key="stt_provider")
        stt_models = ["tiny", "base", "small", "medium", "large-v3"]
        stt = replace(
            defaults.stt,
            model=st.selectbox(
                "Modelo",
                options=stt_models,
                index=_index_of(stt_models, defaults.stt.model, fallback=1),
                help="Modelos más grandes transcriben mejor pero tardan más.",
            ),
        )

        # Sección: TTS Provider
        st.header("🔊 Text-to-Speech")
        tts_providers = ["edge_tts", "coqui_tts"]
        tts = replace(
            defaults.tts,
            provider=st.selectbox(
                "Proveedor",
                options=tts_providers,
                index=_index_of(tts_providers, defaults.tts.provider),
            ),
            voice=st.text_input("Voz", value=defaults.tts.voice),
        )

        # Sección: VAD Settings
        st.header("🗣️ Detección de voz")
        vad = replace(
            defaults.vad,
            sensitivity=st.slider(
                "Sensibilidad (0-3)",
                min_value=0,
                max_value=3,
                value=defaults.vad.sensitivity,
                help="0=muy sensible, 3=poco sensible. 2 recomendado para habla normal.",
            ),
            silence_threshold_ms=st.slider(
                "Umbral de silencio (ms)",
                min_value=500,
                max_value=3000,
                value=defaults.vad.silence_threshold_ms,
                step=100,
                help="Milisegundos de silencio antes de enviar el mensaje.",
            ),
        )

        # Botón para iniciar nueva conversación
        st.divider()
        if st.button("🗑️ Nueva conversación", type="primary"):
            reset_conversation()
            st.rerun()

        return Settings(llm=llm, stt=stt, tts=tts, vad=vad, keyboard=defaults.keyboard)


# ─── Panel principal: Historial de conversación ──────────────────────


def render_conversation(conversation: Conversation) -> None:
    """Renderiza el historial de conversación en el panel principal."""
    st.header(f"💬 Conversación — {conversation.id}")

    visible = [m for m in conversation.messages if m.role != "system"]
    if not visible:
        st.info("Presiona el botón de grabación para iniciar la conversación.")
        return

    for msg in visible:
        with st.chat_message(msg.role):
            st.markdown(msg.content)


# ─── Panel de control de grabación ──────────────────────────────────


def render_recording_control(conversation: Conversation) -> bytes | None:
    """Renderiza el control de grabación.

    Returns:
        Los bytes del audio grabado cuando hay uno nuevo, None en caso contrario.
    """
    _, col2, _ = st.columns([1, 2, 1])

    audio_bytes: bytes | None = None
    icon = STATUS_ICONS[conversation.status]

    with col2:
        st.markdown(
            f"""
            <div style='text-align: center; margin-top: 20px;'>
                <h3>{icon} Estado: {conversation.status.value.upper()}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not conversation.is_active:
            if st.button("🎙️ Iniciar conversación", type="primary", use_container_width=True):
                conversation.start()
                st.rerun()
        else:
            if st.button("⏹️ Detener conversación", type="secondary", use_container_width=True):
                conversation.stop()
                st.rerun()

        if conversation.is_active:
            st.info(
                "Grabá tu mensaje con el botón de abajo: pulsá el micrófono, hablá y "
                "pulsá parar. **El mensaje se envía al parar la grabación.**"
            )

            recording = st.audio_input("🔴 Grabación de voz — pulsá para grabar")
            if recording is not None:
                audio_bytes = recording.getvalue()

            # Solo indica el nivel de entrada: corre en el navegador y no captura
            # nada para la app. Va debajo del grabador para no confundirlo con él.
            render_volume_meter("mic", label="Nivel del micrófono (solo indicador)")

    with st.expander("📊 Info"):
        st.write(f"**Mensajes:** {conversation.message_count}")
        last_user = conversation.last_user_message
        if last_user:
            st.write(f"**Último mensaje tuyo:** {last_user.content[:80]}")

    return audio_bytes


# ─── Pipeline STT → LLM → TTS ───────────────────────────────────────


async def run_turn(
    settings: Settings,
    conversation: Conversation,
    audio_bytes: bytes,
) -> tuple[str, bytes] | None:
    """Ejecuta un turno completo de conversación.

    Returns:
        (formato_audio, bytes_audio) de la respuesta sintetizada, o None si no hubo
        texto que procesar.
    """
    turn = await run_voice_turn(
        Providers.from_settings(settings),
        conversation,
        audio_bytes,
        service=_service,
        language=settings.stt.language,
        model=settings.llm.model,
        voice=settings.tts.voice,
    )
    if turn is None:
        return None
    return turn.synthesis.format, turn.synthesis.audio_data


def process_audio(settings: Settings, conversation: Conversation, audio_bytes: bytes) -> None:
    """Procesa un audio nuevo y actualiza la conversación con el resultado."""
    digest = hashlib.sha256(audio_bytes).hexdigest()
    if st.session_state.get("last_audio_digest") == digest:
        return  # ya procesado: Streamlit re-ejecuta el script en cada interacción
    st.session_state.last_audio_digest = digest

    conversation.status = ConversationStatus.PROCESSING
    try:
        with st.spinner("Transcribiendo y generando respuesta..."):
            result = asyncio.run(run_turn(settings, conversation, audio_bytes))
    except Exception as exc:
        logger.exception("Error procesando el turno de conversación")
        st.error(f"❌ Error: {exc}")
        return
    finally:
        conversation.status = (
            ConversationStatus.RECORDING if conversation.is_active else ConversationStatus.IDLE
        )

    if result is None:
        st.warning("⚠️ No se detectó texto en el audio grabado")
        return

    audio_format, audio_data = result
    if audio_data:
        st.session_state.last_audio = (audio_format, audio_data)
    st.rerun()


# ─── App principal ──────────────────────────────────────────────────


def main() -> None:
    """Entry point de la aplicación Streamlit."""
    st.set_page_config(
        page_title="fluent-speak — Programa con la voz",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("🎙️ fluent-speak")
    st.caption("Asistente de programación conversacional — habla y recibe respuestas en voz")

    if "defaults" not in st.session_state:
        st.session_state.defaults = load_settings()

    settings = render_sidebar(st.session_state.defaults)
    conversation = get_conversation()

    render_conversation(conversation)
    audio_bytes = render_recording_control(conversation)

    # Reproducir la última respuesta antes de procesar la siguiente
    last_audio = st.session_state.get("last_audio")
    if last_audio:
        audio_format, audio_data = last_audio
        st.audio(audio_data, format=f"audio/{audio_format}", autoplay=True)

    if audio_bytes:
        process_audio(settings, conversation, audio_bytes)


if __name__ == "__main__":
    main()
