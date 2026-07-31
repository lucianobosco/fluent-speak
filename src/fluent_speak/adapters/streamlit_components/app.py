"""Streamlit UI — la conversación por voz, con pinta de chat.

El contenido principal es la transcripción y nada más; los controles van en una
línea arriba y la configuración en el panel lateral.

Al empezar una conversación el micrófono **del servidor** queda escuchando (ver
`application/mic_session.py`) y cada frase se envía sola tras la pausa de
silencio. Cada respuesta queda con su reproductor.

Ejecución: streamlit run src/fluent_speak/adapters/streamlit_components/app.py
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import streamlit as st

from fluent_speak.application.mic_session import get_session
from fluent_speak.application.providers import build_llm, build_tts
from fluent_speak.application.voice_turn import DEFAULT_SYSTEM_PROMPT
from fluent_speak.domain.model.conversation import Conversation, ConversationStatus
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.kernel.settings import Settings, load_settings
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

AUTO_IDIOMA = "auto"

# Los que soporta Whisper son casi cien; esta es una lista corta y útil, y el
# valor que venga de la configuración se añade solo si no está.
IDIOMAS = {
    AUTO_IDIOMA: "Detectar automáticamente",
    "es": "Español",
    "en": "Inglés",
    "pt": "Portugués",
    "fr": "Francés",
    "it": "Italiano",
    "de": "Alemán",
    "ca": "Catalán",
    "gl": "Gallego",
    "eu": "Euskera",
    "nl": "Neerlandés",
    "ja": "Japonés",
    "zh": "Chino",
}

STATUS_ICONS = {
    ConversationStatus.IDLE: "⏸️",
    ConversationStatus.RECORDING: "🔴",
    ConversationStatus.PROCESSING: "🔄",
    ConversationStatus.SPEAKING: "🔊",
}

_service = ConversationService()


def _message_key(message) -> str:
    """Clave estable de un mensaje, para colgarle su audio.

    El índice en la lista no sirve: truncar el historial los desplaza.
    """
    return message.timestamp.isoformat()


def _index_of(options: list[str], value: str, fallback: int = 0) -> int:
    """Posición de `value` en el desplegable, o `fallback` si no está en la lista."""
    return options.index(value) if value in options else fallback


# ─── Estado de la app (Streamlit session state) ──────────────────────


def get_conversation() -> Conversation:
    """Devuelve la conversación actual, creándola en la primera ejecución."""
    if "conversation" not in st.session_state:
        st.session_state.conversation = _service.create_conversation(DEFAULT_SYSTEM_PROMPT)
    return st.session_state.conversation


def reset_conversation() -> Conversation:
    """Descarta la conversación actual y empieza una nueva."""
    st.session_state.conversation = _service.create_conversation(DEFAULT_SYSTEM_PROMPT)
    st.session_state.pop("audio_por_mensaje", None)
    st.session_state.pop("ultimo_audio_key", None)
    return st.session_state.conversation


# ─── Micrófonos ──────────────────────────────────────────────────────


@st.cache_data(show_spinner=False, ttl=60)
def _microfonos() -> list[tuple[int | None, str]]:
    """Micrófonos disponibles, como (índice, nombre). El primero es el del sistema."""
    opciones: list[tuple[int | None, str]] = [(None, "Predeterminado del sistema")]
    try:
        from fluent_speak.infrastructure.vad.webrtc_vad import WebRTCVAD

        for mic in WebRTCVAD.list_available_microphones():
            opciones.append((mic["index"], f"[{mic['index']}] {mic['name']}"))
    except Exception as exc:  # noqa: BLE001 - sin extra `mic` o sin acceso al audio
        logger.warning(f"No se pudieron listar micrófonos: {exc}")
    return opciones


# ─── Nivel de entrada ────────────────────────────────────────────────


def _pintar_nivel(nivel: int) -> None:
    st.progress(nivel / 100, text=f"Entrada: {nivel}%")


@st.fragment(run_every=0.4)
def _nivel_en_vivo() -> None:
    _pintar_nivel(get_session().snapshot().input_level)


def render_input_level() -> None:
    """Barra con lo que oye el micrófono del servidor, ya con la ganancia aplicada.

    Antes esto era un medidor en JavaScript que leía el micrófono del navegador:
    bonito, pero medía otra cosa y el deslizador de ganancia no lo movía.
    """
    if get_session().running:
        _nivel_en_vivo()
    else:
        _pintar_nivel(0)
        st.caption("Empezá una conversación para ver el nivel.")


# ─── Listados que vienen del proveedor ──────────────────────────────


@st.cache_data(show_spinner=False, ttl=300)
def _modelos_disponibles(provider: str, api_key: str, host: str) -> list[str]:
    """Modelos que publica el proveedor. Lista vacía si no se puede consultar."""
    settings = Settings()
    settings.llm.provider = provider
    settings.llm.api_key = api_key
    settings.llm.host = host
    try:
        return asyncio.run(build_llm(settings).list_available_models())
    except Exception as exc:  # noqa: BLE001 - el proveedor puede no estar levantado
        logger.warning(f"No se pudieron listar modelos de {provider}: {exc}")
        return []


@st.cache_data(show_spinner=False, ttl=3600)
def _voces_disponibles(provider: str, idioma: str | None) -> list[str]:
    """Voces del proveedor de TTS, filtradas por idioma si se indica."""
    settings = Settings()
    settings.tts.provider = provider
    try:
        tts = build_tts(settings)
        voces = asyncio.run(tts.list_available_voices())
    except Exception as exc:  # noqa: BLE001 - el proveedor puede no estar disponible
        logger.warning(f"No se pudieron listar voces de {provider}: {exc}")
        return []

    if idioma:
        del_idioma = [v for v in voces if v.lower().startswith(f"{idioma.lower()}-")]
        if del_idioma:
            return del_idioma
    return voces


def _selector_con_texto(
    etiqueta: str,
    opciones: list[str],
    valor: str,
    *,
    ayuda_vacia: str,
    key: str,
) -> str:
    """Desplegable si el proveedor respondió; caja de texto si no.

    El valor configurado siempre aparece entre las opciones, aunque el proveedor
    no lo liste: así no se pierde al abrir el panel.
    """
    if not opciones:
        st.caption(f":orange[{ayuda_vacia}]")
        return st.text_input(etiqueta, value=valor, key=f"{key}_texto")

    if valor and valor not in opciones:
        opciones = [valor, *opciones]
    return st.selectbox(etiqueta, options=opciones, index=_index_of(opciones, valor), key=key)


# ─── Configuración lateral ──────────────────────────────────────────


def render_sidebar(defaults: Settings) -> Settings:
    """Renderiza el panel lateral y devuelve la configuración efectiva."""
    with st.sidebar:
        st.title("🎙️ fluent-speak")
        st.caption("Asistente de programación conversacional — hablá y te responde en voz")
        st.divider()

        # El idioma manda sobre la transcripción y sobre qué voces se ofrecen,
        # así que se resuelve antes que ninguna de las dos.
        idiomas = dict(IDIOMAS)
        configurado = defaults.stt.language or AUTO_IDIOMA
        # Whisper soporta casi cien idiomas y la lista de arriba es corta: si el
        # fichero trae uno que no está, se añade en vez de perderlo en silencio.
        idiomas.setdefault(configurado, configurado)

        codigos = list(idiomas)
        idioma = st.selectbox(
            "Idioma",
            options=codigos,
            index=_index_of(codigos, configurado),
            format_func=lambda c: idiomas[c],
            help="Idioma en el que hablás. Filtra también las voces disponibles.",
            key="idioma",
        )
        idioma_stt = None if idioma == AUTO_IDIOMA else idioma

        # ── Micrófono: lo que se toca mientras se habla, así que va primero
        st.subheader("🎚️ Micrófono")

        micros = _microfonos()
        indices = [i for i, _ in micros]
        nombres = dict(micros)
        elegido = st.selectbox(
            "Dispositivo",
            options=indices,
            index=indices.index(defaults.vad.device_index)
            if defaults.vad.device_index in indices
            else 0,
            format_func=lambda i: nombres[i],
            help="Cambiarlo requiere volver a empezar la conversación.",
            key="mic_device",
        )
        if len(micros) == 1:
            st.caption(":orange[No se detectaron micrófonos en el servidor.]")

        render_input_level()

        vad = replace(
            defaults.vad,
            device_index=elegido,
            input_gain=st.slider(
                "Volumen de entrada",
                min_value=0.5,
                max_value=4.0,
                value=float(defaults.vad.input_gain),
                step=0.1,
                help="Multiplica el volumen del micrófono. Subilo si te cuesta que te detecte.",
            ),
            silence_threshold_ms=st.slider(
                "Pausa para responder (ms)",
                min_value=500,
                max_value=3000,
                value=defaults.vad.silence_threshold_ms,
                step=100,
                help="Silencio que tiene que haber para dar tu frase por terminada.",
            ),
            sensitivity=st.select_slider(
                "Sensibilidad",
                options=[0, 1, 2, 3],
                value=defaults.vad.sensitivity,
                help="0 detecta voz con facilidad (y más ruido); 3 es el más estricto.",
            ),
        )

        # ── El resto se toca poco: todo plegado
        with st.expander("🤖 Modelo"):
            providers = ["ollama", "openai", "groq"]
            llm = replace(
                defaults.llm,
                provider=st.selectbox(
                    "Proveedor",
                    options=providers,
                    index=_index_of(providers, defaults.llm.provider),
                    key="llm_provider",
                ),
            )

            if llm.provider == "ollama":
                llm.host = st.text_input("Servidor", value=defaults.llm.host, key="ollama_host")
            else:
                llm.api_key = st.text_input(
                    "API key",
                    type="password",
                    value=defaults.llm.api_key,
                    placeholder="sk-..." if llm.provider == "openai" else "gsk_...",
                    key="llm_api_key",
                )

            llm.model = _selector_con_texto(
                "Modelo",
                _modelos_disponibles(llm.provider, llm.api_key, llm.host),
                defaults.llm.model,
                ayuda_vacia="No se pudo consultar el proveedor; escribí el modelo a mano.",
                key="llm_model",
            )

        with st.expander("🔊 Voz"):
            tts_providers = ["edge_tts", "coqui_tts"]
            tts = replace(
                defaults.tts,
                provider=st.selectbox(
                    "Proveedor",
                    options=tts_providers,
                    index=_index_of(tts_providers, defaults.tts.provider),
                    key="tts_provider",
                ),
            )
            tts.voice = _selector_con_texto(
                "Voz",
                _voces_disponibles(tts.provider, idioma_stt),
                defaults.tts.voice,
                ayuda_vacia="No se pudieron listar las voces; escribí una a mano.",
                key="tts_voice",
            )

        with st.expander("🎤 Transcripción"):
            stt_models = ["tiny", "base", "small", "medium", "large-v3"]
            stt = replace(
                defaults.stt,
                language=idioma_stt,
                model=st.selectbox(
                    "Modelo de Whisper",
                    options=stt_models,
                    index=_index_of(stt_models, defaults.stt.model, fallback=1),
                    help="Los grandes transcriben mejor pero tardan más.",
                    key="stt_model",
                ),
            )

        return Settings(llm=llm, stt=stt, tts=tts, vad=vad, keyboard=defaults.keyboard)


# ─── Barra de controles (arriba, compacta) ──────────────────────────


def render_controls(conversation: Conversation) -> None:
    """Barra estrecha: empezar o terminar la conversación, nivel y estado.

    No hay grabador manual: al empezar una conversación el micrófono queda
    escuchando y cada frase se envía sola tras la pausa configurada.
    """
    session = get_session()
    escuchando = session.running

    boton, estado = st.columns([2, 5], vertical_alignment="center")

    with boton:
        if escuchando:
            if st.button("⏹️ Terminar", type="secondary", width="stretch"):
                session.stop()
                conversation.stop()
                st.rerun()
        elif st.button("🎙️ Nueva conversación", type="primary", width="stretch"):
            conversation = reset_conversation()
            conversation.start()
            session.start(
                st.session_state.settings_actuales,
                conversation,
                _service,
            )
            st.rerun()

    with estado:
        if escuchando:
            st.caption("🔴 Escuchando — hablá y hacé una pausa para que te responda.")
        else:
            st.caption(f"{STATUS_ICONS[conversation.status]} {conversation.status.value}")

    error = session.snapshot().error
    if error:
        st.error(f"❌ Micrófono: {error}")

    st.divider()


# ─── Panel principal: la conversación ────────────────────────────────


def render_conversation(conversation: Conversation) -> None:
    """Renderiza la conversación como contenido principal.

    Cada respuesta del asistente lleva su propio reproductor; la más reciente
    se reproduce sola.
    """
    visible = [m for m in conversation.messages if m.role != "system"]
    if not visible:
        st.caption(
            "Pulsá **Nueva conversación** y hablá. Cada frase se envía sola cuando hacés una pausa."
        )
        return

    audios = {
        **st.session_state.get("audio_por_mensaje", {}),
        **get_session().snapshot().audio_by_message,
    }
    ultimo = st.session_state.get("ultimo_audio_key")

    for msg in visible:
        with st.chat_message(msg.role):
            st.markdown(msg.content)

            audio = audios.get(_message_key(msg))
            if audio is not None:
                audio_format, audio_data = audio
                st.audio(
                    audio_data,
                    format=f"audio/{audio_format}",
                    # Si escucha el servidor, ya sonó por sus altavoces
                    autoplay=_message_key(msg) == ultimo and not get_session().running,
                )


@st.fragment(run_every=1.0)
def _refresco_en_vivo(conversation: Conversation) -> None:
    """Repinta la conversación cada segundo mientras escucha el hilo del micrófono."""
    render_conversation(conversation)


def render_live_conversation(conversation: Conversation) -> None:
    """Pinta la conversación, refrescándola sola si hay una sesión escuchando."""
    if get_session().running:
        _refresco_en_vivo(conversation)
    else:
        render_conversation(conversation)


# ─── App principal ──────────────────────────────────────────────────


def main() -> None:
    """Entry point de la aplicación Streamlit."""
    st.set_page_config(
        page_title="fluent-speak — Programa con la voz",
        page_icon="🎙️",
        layout="wide",
    )

    if "defaults" not in st.session_state:
        st.session_state.defaults = load_settings()

    settings = render_sidebar(st.session_state.defaults)
    # La sesión de micrófono corre en otro hilo y necesita la configuración
    # vigente en el momento de arrancar
    st.session_state.settings_actuales = settings
    conversation = get_conversation()

    render_controls(conversation)
    render_live_conversation(conversation)


if __name__ == "__main__":
    main()
