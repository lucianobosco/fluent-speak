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
from pathlib import Path

import streamlit as st

from fluent_speak.application.enrollment import enroll, record_reference
from fluent_speak.application.level_monitor import get_level_monitor
from fluent_speak.application.mic_session import get_session
from fluent_speak.application.providers import (
    Providers,
    build_llm,
    build_speaker_verifier,
    build_tts,
)
from fluent_speak.application.voice_turn import DEFAULT_SYSTEM_PROMPT
from fluent_speak.application.warmup import warm_up
from fluent_speak.domain.model.conversation import Conversation, ConversationStatus
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.kernel.settings import (
    Settings,
    load_recommended,
    load_settings,
    save_settings,
)
from fluent_speak.shared.logger_config import get_logger, recent_logs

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

MODELOS_WHISPER = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
)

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


# ─── Enrolamiento de la voz ──────────────────────────────────────────

SEGUNDOS_ENROLAMIENTO = 12

# Un texto con variedad de sonidos y las palabras técnicas de siempre: la huella
# sale mucho más estable leyendo algo preparado que improvisando.
TEXTO_ENROLAMIENTO = """
Probando el micrófono para que reconozcas mi voz. Hoy quiero repasar el ticket
del backlog, revisar los logs del deploy y mirar si el pull request de ayer ya
está mergeado. Después miramos el bucket, la query de BigQuery y los errores que
salieron en Sentry. Si todo va bien, cerramos el sprint esta semana.
""".strip()


def render_enrolamiento(device_index: int | None, gain: float, defaults: Settings, avisos) -> None:
    """Botón para volver a grabar la voz de referencia.

    La huella depende del micrófono: la grabada con un micro de mesa no vale
    para unos cascos bluetooth, y el sistema acaba rechazando a su propio dueño.
    """
    if not defaults.speaker.enabled:
        st.caption("Reconocimiento de voz desactivado.")
        return

    if st.button("🫆 Enrolar mi voz", width="stretch", help=f"Graba {SEGUNDOS_ENROLAMIENTO} s"):
        st.session_state.enrolando = True

    if st.session_state.get("enrolando"):
        with avisos:
            _enrolar(device_index, gain, defaults)
        st.session_state.enrolando = False


def _enrolar(device_index: int | None, gain: float, defaults: Settings) -> None:
    with st.status(f"Leé esto en voz alta ({SEGUNDOS_ENROLAMIENTO} s)…", expanded=True) as estado:
        st.info(TEXTO_ENROLAMIENTO)
        barra = st.progress(0.0)

        # Los dos tienen el micrófono abierto y estorbarían a la grabación
        get_level_monitor().stop()
        if get_session().running:
            estado.update(label="Terminá la conversación antes de enrolar", state="error")
            return

        try:
            pcm = asyncio.run(
                record_reference(
                    device_index,
                    seconds=SEGUNDOS_ENROLAMIENTO,
                    input_gain=gain,
                    on_progress=lambda s: barra.progress(min(1.0, s / SEGUNDOS_ENROLAMIENTO)),
                )
            )
            ok, mensaje = enroll(build_speaker_verifier(defaults), pcm)
        except Exception as exc:  # se registra y se enseña, no debe romper el panel
            logger.exception("Falló el enrolamiento")
            estado.update(label=f"No se pudo enrolar: {exc!r}", state="error")
            return

        estado.update(label=mensaje, state="complete" if ok else "error")


# ─── Guardar y restaurar ─────────────────────────────────────────────

# Widgets con `key`: hay que soltarlos para que vuelvan a leer del fichero
_CLAVES_WIDGET = (
    "idioma",
    "mic_device",
    "mic_gain",
    "llm_provider",
    "ollama_host",
    "llm_api_key",
    "llm_model",
    "llm_model_texto",
    "tts_provider",
    "tts_voice",
    "tts_voice_texto",
    "stt_model",
    "stt_provider",
)


def autoguardar(settings: Settings) -> None:
    """Escribe la configuración en cuanto cambia algo.

    Guardar es barato —unos pocos KB— así que no hace falta un botón. Lo que sí
    lo necesita es *preparar*, que puede bajar gigas: si se disparara solo,
    mover un desplegable para mirar opciones empezaría una descarga.
    """
    if settings.to_dict() == st.session_state.defaults.to_dict():
        return
    try:
        save_settings(settings)
    except OSError as exc:
        st.caption(f":orange[No se pudo guardar: {exc}]")
        return
    st.session_state.defaults = settings


def render_persistence(settings: Settings, avisos) -> None:
    """Guardar los cambios en el fichero, o descartarlos.

    Sin esto, lo que se toca en el panel vive solo en la pestaña y se pierde al
    recargar.

    Args:
        avisos: Contenedor de la columna derecha donde sale el progreso, para no
            apretujar la descarga de modelos dentro del panel lateral.
    """
    preparar, restaurar = st.columns(2)

    with preparar:
        pulsado = st.button(
            "⬇️ Preparar",
            width="stretch",
            help="Descarga y carga los modelos de esta configuración",
        )

    if pulsado:
        with avisos:
            _preparar_modelos(settings)

    with restaurar:
        if st.button(
            "↩️ Restablecer",
            width="stretch",
            help="Vuelve al perfil recomendado, el más fluido",
        ):
            # Recargar el fichero ya no sirve de nada: se guarda solo en cada
            # cambio, así que restaurar significa volver al perfil de referencia.
            recomendado = load_recommended()
            for clave in _CLAVES_WIDGET:
                st.session_state.pop(clave, None)
            save_settings(recomendado)
            st.session_state.defaults = recomendado
            st.toast("Perfil recomendado restablecido", icon="↩️")
            st.rerun()


def _preparar_modelos(settings: Settings) -> None:
    """Descarga y carga lo que haga falta para la configuración guardada.

    Se hace aquí y no al empezar a hablar: cambiar de modelo puede bajar varios
    GB, y esperar eso justo después de pulsar «Nueva conversación» es lo peor.
    """
    with st.status("Preparando modelos…", expanded=True) as estado:
        linea = st.empty()

        def paso(nombre: str) -> None:
            linea.write(f"⏳ {nombre}…")

        def progreso(nombre: str, detalle: str) -> None:
            linea.write(f"⏳ {nombre} — {detalle}")

        try:
            tiempos = asyncio.run(
                warm_up(
                    Providers.from_settings(settings),
                    language=settings.stt.language,
                    model=settings.llm.model,
                    voice=settings.tts.voice,
                    speaker_verifier=build_speaker_verifier(settings),
                    on_step=paso,
                    on_progress=progreso,
                )
            )
        except Exception as exc:  # noqa: BLE001 - hay que verlo, no romper el panel
            estado.update(label=f"Guardado, pero algo falló: {exc}", state="error")
            return

        resumen = ", ".join(f"{k} {v:.1f}s" for k, v in tiempos.items())
        linea.write(f"✅ {resumen}" if resumen else "✅ Sin nada que descargar")
        estado.update(label="Modelos listos", state="complete")


# ─── Depuración ──────────────────────────────────────────────────────


@st.fragment(run_every=2.0)
def _registro_en_vivo(nivel: str | None, lineas: int) -> None:
    entradas = recent_logs(limit=lineas, level=nivel)
    st.code("\n".join(entradas) if entradas else "sin actividad", language="log")


def render_debug_panel() -> None:
    """Últimas líneas del registro.

    Cambiar de modelo o de proveedor no compila nada, pero sí dispara descargas
    de varios GB la primera vez. Sin verlas parece que la app se colgó.
    """
    with st.expander("🐞 Registro", expanded=True):
        nivel = st.selectbox(
            "Nivel",
            options=["todo", "INFO", "WARNING", "ERROR"],
            index=0,
            key="log_level",
        )
        _registro_en_vivo(None if nivel == "todo" else nivel, 40)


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
def _nivel_en_vivo(device_index: int | None, gain: float) -> None:
    """Nivel en vivo, venga de la sesión o del medidor suelto."""
    sesion = get_session()
    if sesion.running:
        _pintar_nivel(sesion.snapshot().input_level)
        return

    monitor = get_level_monitor()
    monitor.start(device_index, gain)
    _pintar_nivel(monitor.level)
    if monitor.error:
        st.caption(f":orange[{monitor.error}]")


def render_input_level(device_index: int | None = None, gain: float = 1.0) -> None:
    """Barra con lo que oye el micrófono del servidor, ya con la ganancia aplicada.

    Se mueve también sin conversación: para comprobar el micrófono hace falta
    verlo *antes* de empezar. Fuera de sesión mide un hilo aparte que solo mide;
    dentro, el propio VAD.
    """
    _nivel_en_vivo(device_index, gain)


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


@st.cache_data(show_spinner=False, ttl=60)
def _voces_disponibles(provider: str, idioma: str | None, voz_actual: str = "") -> list[str]:
    """Voces del proveedor de TTS, filtradas por idioma si se indica."""
    settings = Settings()
    settings.tts.provider = provider
    settings.tts.voice = voz_actual
    try:
        tts = build_tts(settings)
        voces = asyncio.run(tts.list_available_voices())
    except Exception as exc:  # noqa: BLE001 - el proveedor puede no estar disponible
        logger.warning(f"No se pudieron listar voces de {provider}: {exc}")
        return []

    # Los WAV de Coqui son rutas, no códigos de idioma: filtrar los aplastaría
    if idioma and not any(v.endswith(".wav") for v in voces):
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


def render_sidebar(defaults: Settings, avisos) -> Settings:
    """Renderiza el panel lateral y devuelve la configuración efectiva."""
    with st.sidebar:
        # El idioma manda sobre la transcripción y sobre qué voces se ofrecen,
        # así que se resuelve antes que ninguna de las dos.
        expansor_idioma = st.expander("🌍 Idioma", expanded=False)
        with expansor_idioma:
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

        # ── Micrófono: el nivel ya se ve arriba, así que esto va plegado
        with st.expander("🎚️ Micrófono"):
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

            # Sin deslizador de ganancia: PulseAudio ya expone el volumen de la
            # fuente y se aplica antes que nosotros. Un segundo multiplicador
            # solo amplifica también el ruido. Queda `input_gain` en el fichero
            # para dispositivos ALSA crudos que entran realmente bajos.
            ganancia = float(defaults.vad.input_gain)

            vad = replace(
                defaults.vad,
                device_index=elegido,
                input_gain=ganancia,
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
        with st.expander("🫆 Reconocimiento de voz"):
            speaker = replace(
                defaults.speaker,
                enabled=st.toggle(
                    "Solo responder a mi voz",
                    value=defaults.speaker.enabled,
                    help="Evita que el ruido de fondo acabe en Whisper, que sobre "
                    "ruido no calla: inventa muletillas.",
                    key="speaker_enabled",
                ),
            )
            if speaker.enabled:
                speaker.threshold = st.slider(
                    "Exigencia",
                    min_value=0.10,
                    max_value=0.80,
                    value=float(defaults.speaker.threshold),
                    step=0.01,
                    help="Parecido mínimo con tu voz enrolada. Si te rechaza a vos, bajalo.",
                    key="speaker_threshold",
                )
                ultimo = get_session().snapshot().last_similarity
                if ultimo is not None:
                    st.caption(f"Último parecido medido: **{ultimo:.2f}**")
                render_enrolamiento(elegido, ganancia, defaults, avisos)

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

        with st.expander("🔊 Texto a voz"):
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
                _voces_disponibles(tts.provider, idioma_stt, defaults.tts.voice),
                defaults.tts.voice,
                ayuda_vacia="No se pudieron listar las voces; escribí una a mano.",
                key="tts_voice",
            )

        with st.expander("🎤 Voz a texto"):
            stt_models = list(MODELOS_WHISPER)
            # Si el fichero trae uno que no está en la lista, se añade en vez de
            # ignorarlo: si no, la UI pisaba la configuración sin avisar
            if defaults.stt.model and defaults.stt.model not in stt_models:
                stt_models.insert(0, defaults.stt.model)

            stt = replace(
                defaults.stt,
                language=idioma_stt,
                model=st.selectbox(
                    "Modelo de Whisper",
                    options=stt_models,
                    index=_index_of(stt_models, defaults.stt.model, fallback=1),
                    help="Los grandes transcriben mejor pero tardan más. "
                    "turbo es casi tan bueno como large-v3 y bastante más rápido.",
                    key="stt_model",
                ),
            )

        efectiva = Settings(
            llm=llm,
            stt=stt,
            tts=tts,
            vad=vad,
            speaker=speaker,
            keyboard=defaults.keyboard,
        )
        autoguardar(efectiva)
        render_persistence(efectiva, avisos)

        # 3. Sin este hueco, el desplegable del último panel se abre fuera de la
        # vista y no se ven las opciones de abajo.
        st.markdown("<div style='height: 22rem'></div>", unsafe_allow_html=True)

        return efectiva


# ─── Barra de controles (arriba, compacta) ──────────────────────────


def _estado_en_vivo() -> None:
    """Estado mientras hay sesión. Ya no precalienta: eso lo hace guardar."""
    st.caption("🔴 Escuchando — hablá y hacé una pausa.")


def render_controls(conversation: Conversation, settings: Settings) -> None:
    """Botón de empezar/terminar y estado. Va arriba del todo en el panel lateral."""
    session = get_session()
    escuchando = session.running

    if escuchando:
        if st.button("⏹️  Terminar conversación", type="secondary", width="stretch"):
            session.stop()
            conversation.stop()
            st.rerun()
        _estado_en_vivo()
    else:
        if st.button("🎙️  Nueva conversación", type="primary", width="stretch"):
            conversation = reset_conversation()
            conversation.start()
            session.start(settings, conversation, _service)
            st.rerun()

    # El nivel va aquí, pegado al botón: sirve para comprobar el micrófono
    # antes de empezar, no solo mientras hablás.
    render_input_level(settings.vad.device_index, settings.vad.input_gain)

    error = session.snapshot().error
    if error:
        st.error(f"Micrófono: {error}", icon="🎤")


# ─── Panel principal: la conversación ────────────────────────────────


ESTILO_CHAT = """
<style>
/* El título lo pone st.logo en la cabecera del sidebar */
/* El botón de empezar, en verde: es la acción buena y la única primaria */
[data-testid="stSidebar"] button[kind="primary"] {
    background-color: #1f9d55;
    border-color: #1f9d55;
    color: #fff;
}
[data-testid="stSidebar"] button[kind="primary"]:hover {
    background-color: #197f45;
    border-color: #197f45;
}
/* La conversación se lee mejor en una columna estrecha y centrada */
section.main .block-container {
    max-width: 62rem;
    padding-top: 2.5rem;
}
/* Burbujas: bordes suaves y aire alrededor */
[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.7rem;
    border: 1px solid rgba(128, 128, 128, 0.16);
    background: rgba(128, 128, 128, 0.05);
}
/* Lo que decís vos, algo destacado y desplazado a la derecha */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(99, 132, 255, 0.10);
    border-color: rgba(99, 132, 255, 0.28);
    margin-left: 3.5rem;
}
/* El reproductor de cada respuesta, discreto */
[data-testid="stChatMessage"] audio {
    height: 32px;
    margin-top: 0.5rem;
    opacity: 0.75;
}
[data-testid="stChatMessage"] audio:hover { opacity: 1; }
/* Sin scroll horizontal si llega un bloque de código largo */
[data-testid="stChatMessage"] pre { overflow-x: auto; }
</style>
"""


def render_conversation(conversation: Conversation) -> None:
    """La conversación, como contenido principal y con aspecto de chat.

    Cada respuesta lleva su reproductor; la más reciente suena sola salvo que ya
    la haya reproducido el servidor.
    """
    visible = [m for m in conversation.messages if m.role != "system"]
    if not visible:
        _pantalla_vacia()
        return

    audios = {
        **st.session_state.get("audio_por_mensaje", {}),
        **get_session().snapshot().audio_by_message,
    }
    ultimo = st.session_state.get("ultimo_audio_key")

    for msg in visible:
        with st.chat_message(msg.role, avatar="🧑" if msg.role == "user" else "🎙️"):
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


def _pantalla_vacia() -> None:
    """Estado inicial: ni tabla ni aviso, solo una invitación a hablar."""
    escuchando = get_session().running
    titulo = "Te escucho" if escuchando else "Empezá una conversación"
    detalle = (
        "Hablá normal. Cuando hagas una pausa, te respondo."
        if escuchando
        else "Pulsá <b>Nueva conversación</b> en el panel lateral."
    )
    st.markdown(
        f"""
        <div style="text-align:center; opacity:0.55; padding:5rem 1rem;">
            <div style="font-size:3rem; line-height:1;">🎙️</div>
            <div style="font-size:1.15rem; margin-top:0.9rem;">{titulo}</div>
            <div style="font-size:0.9rem; margin-top:0.35rem;">{detalle}</div>
        </div>
        """,
        unsafe_allow_html=True,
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

    st.logo(str(Path(__file__).parent / "logo.svg"), size="large")
    st.markdown(ESTILO_CHAT, unsafe_allow_html=True)

    conversation = get_conversation()

    # Los controles van arriba del panel, pero se dibujan al final: el botón hace
    # rerun, y si se ejecutara antes que el resto del panel, Streamlit descartaría
    # el estado de los desplegables que nunca llegaron a renderizarse (se perdía
    # el micrófono elegido). Se reserva el hueco y se rellena después.
    with st.sidebar:
        hueco_controles = st.container()
        st.divider()

    # La conversación manda: ocupa todo el ancho. La actividad va debajo, a lo
    # ancho también, en vez de flotando en una columna lateral estrecha.
    zona_chat = st.container()
    zona_actividad = st.container()
    with zona_actividad:
        avisos = st.container()
        panel_registro = st.container()

    settings = render_sidebar(st.session_state.defaults, avisos)
    st.session_state.settings_actuales = settings

    with hueco_controles:
        render_controls(conversation, settings)

    with zona_chat:
        render_live_conversation(conversation)

    with panel_registro:
        st.divider()
        render_debug_panel()


if __name__ == "__main__":
    main()
