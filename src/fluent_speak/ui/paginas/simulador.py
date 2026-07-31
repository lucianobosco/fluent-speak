"""Dos agentes hablando solos, en vivo.

La página no carga ni un modelo: encarga la conversación por Redis y el
simulador —que vive en otro proceso, con la GPU— la levanta y va publicando los
turnos. Acá solo se leen.
"""

import base64

import pandas as pd
import streamlit as st

from fluent_speak.simulator import PERFILES
from fluent_speak.ui.comun import canal, diff_palabras

A_MEDIDA = "Escribir el mío"

# Los perfiles por defecto llevan un **objetivo en conflicto**, no solo un
# carácter. Dos temperamentos distintos convergen igual en un rato; dos
# objetivos incompatibles es lo que sostiene una charla larga.
PERSONA_A = (
    "Te llamás Ana. Querés que nada salga a producción sin estar probado, y "
    "cada vez que alguien propone ir rápido pedís una garantía concreta. "
    "No te conformás con un 'confiá en mí'."
)
PERSONA_B = (
    "Te llamás Beto. Querés cerrar esto hoy y te parece que probar de más es "
    "perder tiempo. Cada vez que te piden una garantía, ofrecés el atajo más "
    "corto que se te ocurra."
)


def _perfil(nombre: str, columna, por_defecto: str, escrito: str) -> str:
    """Un perfil de la lista, o el que escribas vos."""
    elegido = columna.selectbox(
        f"Perfil de {nombre}",
        [*PERFILES, A_MEDIDA],
        index=list(PERFILES).index(por_defecto),
        key=f"perfil-{nombre}",
    )
    if elegido == A_MEDIDA:
        return columna.text_area(f"Cómo es {nombre}", escrito, height=150)
    columna.caption(PERFILES[elegido])
    return f"Te llamás {nombre}. {PERFILES[elegido]}"


def _marca(estado: str | None) -> str:
    return {"corriendo": "⏺", "encargada": "⏳"}.get(estado or "", "✓")


st.title("Simulador · dos agentes hablando solos")
st.caption(
    "Vos tirás la primera frase, como si fueras uno más. De ahí en adelante hablan entre "
    "ellos, y cada uno le contesta a **lo que entendió**, que no siempre es lo que el "
    "otro dijo."
)

c = canal()
if not c.available:
    st.error(
        "Falta el canal. El simulador publica los turnos en Redis y esta página los lee. "
        "Levantalo con `docker compose up -d redis`.",
        icon="🔌",
    )
    st.stop()


# ── Qué conversación estoy mirando ──────────────────────────────────

c.sweep()  # por si quedó alguna a medio borrar de una sesión anterior
# Y cerrar las que quedaron en "corriendo" sin nadie corriéndolas: si no, el
# canal cree que está ocupado y no deja arrancar ninguna más
if rescatadas := c.rescatar_colgadas():
    st.warning(
        f"Cerré {len(rescatadas)} conversación(es) que habían quedado a medias porque "
        "el simulador se reinició. Ya podés arrancar otra.",
        icon="🧹",
    )
guardadas = c.conversations()
elegida = st.session_state.get("conversacion")
if elegida not in {x["id"] for x in guardadas}:
    elegida = c.current() or (guardadas[0]["id"] if guardadas else None)
    st.session_state["conversacion"] = elegida


def _olvidar_lo_mirado() -> None:
    for clave in ("turnos_vistos", "audios", "_mirando", "_pista", "_pista_desde"):
        st.session_state.pop(clave, None)


# El chat a la izquierda y las conversaciones a la derecha, como dos paneles
# fijos. El de la derecha es angosto: es un índice, no contenido.
corriendo_algo = c.busy()
# La derecha se ensancha porque ahora no es solo un índice: lleva el formulario
# entero y los perfiles, que hay que poder leer.
CHAT, LISTA = st.columns([2, 1.25], gap="medium")

# Las dos columnas abren igual —línea y título— para que se lean como dos
# paneles a la par y no como contenido suelto contra un índice
with CHAT:
    st.divider()
    st.subheader("Chat")

with LISTA:
    st.divider()
    st.subheader("Conversaciones")
    if st.button("Nueva conversación", width="stretch", type="secondary", disabled=corriendo_algo):
        st.session_state["conversacion"] = None
        _olvidar_lo_mirado()
        st.rerun()
    if not guardadas:
        st.caption("Ninguna todavía.")
    else:
        for conversacion in guardadas:
            ident = conversacion["id"]
            actual = ident == elegida
            fila, papelera = st.columns([5, 1])
            etiqueta = (
                f"{_marca(conversacion.get('estado'))} "
                f"{(conversacion.get('apertura') or 'sin apertura')[:42]}"
            )
            if fila.button(
                etiqueta,
                key=f"ir-{ident}",
                width="stretch",
                type="primary" if actual else "secondary",
                help=f"{conversacion.get('turnos_dados', 0)} turnos · {ident}",
            ):
                st.session_state["conversacion"] = ident
                _olvidar_lo_mirado()
                st.rerun()
            if papelera.button("🗑", key=f"borrar-{ident}", help="Borrar esta"):
                c.delete(ident)
                st.session_state.pop("conversacion", None)
                _olvidar_lo_mirado()
                st.rerun()

        st.divider()
        if st.button("Borrar todas", width="stretch"):
            c.delete_all()
            st.session_state.pop("conversacion", None)
            _olvidar_lo_mirado()
            st.rerun()

# ── Encargar una conversación ───────────────────────────────────────

corriendo = c.running(elegida)
encargada = c.state(elegida).get("estado") == "encargada"

with LISTA, st.form("encargo", border=True):
    apertura = st.text_area(
        "Decile algo para empezar",
        height=120,
        placeholder="se me cayó el deploy y no sé por dónde mirar",
        disabled=corriendo or encargada,
    )
    cuantos, boton = st.columns([1, 1.4], vertical_alignment="bottom")
    turnos = cuantos.number_input(
        "Turnos",
        0,
        2000,
        20,
        step=2,
        disabled=corriendo or encargada,
        help="Cuántos turnos en total, contando a los dos. **Cero es sin límite**: "
        "siguen hasta que les des a Parar. A unos cuatro segundos por turno, cien "
        "turnos son casi siete minutos.",
    )
    arrancar = boton.form_submit_button(
        "Arrancar", type="primary", disabled=corriendo or encargada, width="stretch"
    )

    with st.expander("Quiénes son, y con qué voz", expanded=False):
        st.caption(
            "Esto se le pega al prompt de sistema de cada uno: define **quién es**, no "
            "qué dice. De qué hablan lo decide tu frase de arriba."
        )
        st.info(
            "**Para que no se enganchen en un bucle de acuerdo, dales objetivos que "
            "choquen, no solo caracteres distintos.** Dos temperamentos convergen igual "
            "en veinte turnos; dos objetivos incompatibles no. Y que cada uno tenga algo "
            "concreto que defender o conseguir.\n\n"
            "Funciona: *quiere cerrar hoy* contra *no firma sin garantías* · *defiende "
            "una opción y tiene datos* contra *desconfía y pide pruebas* · *sabe algo "
            "que el otro no* contra *tiene que averiguarlo*.\n\n"
            "No funciona: *empático* contra *egocéntrico* a secas, ni dos que solo "
            "difieren en el tono. Ni personajes sin nada en juego — terminan "
            "felicitándose.",
            icon="💡",
        )
        # Uno debajo del otro: en una columna angosta, dos en paralelo no se leen
        persona_a = _perfil("Ana", st, "El que inventa ejemplos", PERSONA_A)
        voz_a = st.text_input("Voz de Ana", "es-AR-ElenaNeural")
        st.divider()
        persona_b = _perfil("Beto", st, "El que quiere cerrar", PERSONA_B)
        voz_b = st.text_input("Voz de Beto", "es-AR-TomasNeural")
        st.divider()
        empujon = st.number_input(
            "Empujón cada N turnos",
            0,
            30,
            6,
            help="Cada tantos turnos se le mete al que habla un aviso invisible para "
            "que cambie de tercio: cerrar el tema, traer un dato nuevo, contradecir "
            "algo. No le dice de qué hablar, solo que deje de dar vueltas. Cero lo apaga.",
        )
        frase_final = st.text_input(
            "Terminar cuando digan",
            "IDEA ELEGIDA",
            help="Si un turno contiene esta frase, la conversación termina ahí. Es lo "
            "que deja pararlas por acuerdo y no por número de turnos. Vacío la apaga.",
        )
        modelo = st.text_input(
            "Modelo para los dos", "", placeholder="por defecto, el de config/brain.toml"
        )

if arrancar:
    if not apertura.strip():
        LISTA.warning("Escribile algo para arrancar.")
    elif not c.request(
        {
            "apertura": apertura,
            "turnos": turnos,
            "modelo": modelo,
            "voz_a": voz_a,
            "voz_b": voz_b,
            "persona_a": persona_a,
            "persona_b": persona_b,
            "empujon": empujon,
            "frase_final": frase_final,
        }
    ):
        LISTA.warning("Ya hay una en marcha. Esperá a que termine o pará esa.")
    else:
        _olvidar_lo_mirado()
        st.rerun()

seguido_col, parar_col = CHAT.columns([2, 1], vertical_alignment="center")
seguido = seguido_col.toggle(
    "Escuchar seguido",
    value=True,
    help="Reproduce los turnos uno detrás de otro, sin que tengas que darle al play. "
    "Los que vayan llegando se encolan solos.",
)
if parar_col.button("⏹ Parar", key="parar", width="stretch", disabled=not corriendo_algo):
    c.ask_stop()
    if not c.vivo():
        # Nadie la está corriendo: pararla es cerrarla, no esperar a que se entere
        c.finish({"error": "parada a mano"}, elegida)
    st.rerun()


# ── El hilo ─────────────────────────────────────────────────────────


def _pintar() -> None:
    from fluent_speak.simulator import Turn, summarize

    estado = c.state(elegida)
    vistos: list = st.session_state.setdefault("turnos_vistos", [])
    audios: dict = st.session_state.setdefault("audios", {})

    # Cambiar de conversación en el selector no puede mezclar los turnos de una
    # con los de otra
    if st.session_state.get("_mirando") != elegida:
        st.session_state["_mirando"] = elegida
        vistos.clear()
        audios.clear()

    # Si la lista encogió, arrancó una conversación nueva
    if c.count(elegida) < len(vistos):
        vistos.clear()
        audios.clear()

    # Solo lo nuevo: traer los veinte turnos con su audio en cada refresco eran
    # megas por sondeo, y con las voces que devuelven WAV se caía
    for crudo in c.turns(desde=len(vistos), ident=elegida):
        turno = Turn(**crudo)
        if turno.audio_b64:
            audios[turno.numero] = (base64.b64decode(turno.audio_b64), turno.audio_format)
        turno.audio_b64 = ""
        vistos.append(turno)

    # El audio en memoria también se acota: en una charla sin límite guardar
    # todos los bytes de la sesión no acaba bien
    if len(audios) > 60:
        for numero in sorted(audios)[:-60]:
            audios.pop(numero, None)

    if estado.get("estado") == "encargada":
        st.info("Encargada. Esperando a que el simulador la levante…", icon="⏳")
        if not c.pending():
            st.caption("Ya la tomó alguien.")
        else:
            st.caption(
                "Si tarda, fijate que el servicio esté corriendo: `docker compose up -d simulador`"
            )
        return

    if not vistos:
        st.info("Todavía no hablaron. Tirales una frase y mirá qué hacen.")
        return

    resumen = summarize(vistos)

    # Estado y métricas en un solo renglón de texto chico. Cuatro tarjetas
    # `st.metric` se comían media pantalla para decir cuatro números, y lo que
    # tiene que mandar acá es el chat.
    tope = estado.get("turnos") or 0
    if estado.get("estado") == "corriendo":
        de_cuantos = f" de {tope}" if tope else " · sin límite"
        marca = f"⏺ **En marcha** · turno {len(vistos)}{de_cuantos}"
    else:
        marca = f"✓ **Terminada** · {len(vistos)} turnos"

    if resumen.turns:
        deriva = "📈 va empeorando" if resumen.acumula_error else "estable"
        st.markdown(
            f"<div style='font-size:0.82rem;opacity:.75;margin:-.4rem 0 .4rem'>{marca}"
            f" &nbsp;·&nbsp; turno típico <b>{resumen.median_turn_s:.1f}s</b>"
            f" &nbsp;·&nbsp; peor <b>{resumen.worst_turn_s:.1f}s</b>"
            f" &nbsp;·&nbsp; se pierde al oír <b>{resumen.mean_wer:.1%}</b>"
            f" &nbsp;·&nbsp; se repiten <b>{resumen.repeticion:.0%}</b>"
            f" &nbsp;·&nbsp; {deriva}</div>",
            unsafe_allow_html=True,
        )
        if resumen.acumula_error:
            st.caption(
                "⚠️ La segunda mitad se entiende peor que la primera: un malentendido "
                "temprano se está arrastrando al resto de la charla."
            )
    else:
        st.caption(marca)

    if apertura_dicha := estado.get("apertura"):
        st.chat_message("user", avatar="🧑").write(apertura_dicha)

    if seguido:
        _reproductor_encadenado(vistos, audios)

    with st.container(height=680, border=True):
        for turno in vistos:
            _turno(turno, audios.get(turno.numero), estado, mudo=seguido)

    if resumen.turns > 2 and estado.get("estado") != "corriendo":
        st.subheader("¿Se acumula el error?")
        st.caption("Cada punto es un turno. Si la línea sube, la charla se va degradando.")
        st.line_chart(pd.DataFrame({"se perdió": resumen.drift}, index=range(1, resumen.turns + 1)))


def _reproductor_encadenado(vistos: list, audios: dict) -> None:
    """Encadena los turnos con un solo reproductor, sin iframe.

    Esto NO puede vivir en un componente HTML propio, que es donde estaba antes:
    los componentes se dibujan dentro de un iframe, y el navegador solo deja
    sonar sin permiso explícito en el documento donde hubo un clic. El clic en
    "Arrancar" ocurre en la página, no dentro del iframe, así que ahí adentro el
    audio quedaba mudo para siempre.

    Con `st.audio` el reproductor es del documento principal, hereda ese permiso
    y suena. El encadenado lo lleva Python: sabe cuánto dura cada turno, así que
    sabe cuándo toca el siguiente.
    """
    import time

    pistas = [t for t in vistos if t.numero in audios]
    if not pistas:
        return

    indice = st.session_state.get("_pista", 0)
    desde = st.session_state.get("_pista_desde")
    if desde is None:
        st.session_state["_pista_desde"] = desde = time.monotonic()

    # ¿Terminó el que sonaba? Entonces va el siguiente
    while indice < len(pistas) - 1:
        dura = pistas[indice].audio_s or 4.0
        if time.monotonic() - desde < dura:
            break
        indice += 1
        desde = time.monotonic()
    st.session_state["_pista"] = indice
    st.session_state["_pista_desde"] = desde

    actual = pistas[indice]
    datos, formato = audios[actual.numero]
    faltan = len(pistas) - indice - 1
    st.caption(
        f"▶ sonando el turno {actual.numero} · {actual.actor}"
        + (f"  ·  {faltan} en cola" if faltan else "  ·  al día")
    )
    # Los mismos bytes en el mismo sitio: Streamlit reusa el elemento y el audio
    # sigue sonando entre refrescos. Solo se rehace al cambiar de turno.
    st.audio(datos, format=f"audio/{formato}", autoplay=True)


def _turno(turno, audio, estado, mudo: bool = False) -> None:
    es_primero = turno.actor == estado.get("a", "Ana")
    with st.chat_message("assistant", avatar="🅰️" if es_primero else "🅱️"):
        cabecera, tiempo = st.columns([4, 1])
        cabecera.markdown(f"**{turno.actor}** · turno {turno.numero}")
        tiempo.caption(f"{turno.total_s:.1f}s")

        if not turno.dicho.strip():
            st.warning("No contestó nada. La conversación se corta acá.")
            return

        st.write(turno.dicho)
        # Con "escuchar seguido" el audio lo maneja el reproductor de arriba;
        # veinte reproductores redibujándose cada dos segundos no aportan nada
        if audio and not mudo:
            st.audio(audio[0], format=f"audio/{audio[1]}")

        otro = "Beto" if es_primero else "Ana"
        if turno.wer > 0:
            st.caption(f"{otro} oyó: {diff_palabras(turno.dicho, turno.entendido)}")
            st.caption(f"se perdió el {turno.wer:.1%}")
        else:
            st.caption(f"{otro} lo oyó entero, sin perder nada.")

        with st.expander("Cuánto tardó cada parte"):
            st.bar_chart(
                pd.DataFrame(
                    {
                        "segundos": [turno.pensar_s, turno.hablar_s, turno.escuchar_s],
                    },
                    index=["pensar", "hablar", "escuchar"],
                ),
                horizontal=True,
            )
            st.caption(f"Le llegó: _{turno.escuchado}_")


# El auto-refresco se apaga solo cuando no hay nada que esperar: dejarlo
# golpeando Redis cada dos segundos para siempre no tiene sentido.
# Con "escuchar seguido" hay que seguir refrescando aunque la conversación
# haya terminado: el refresco es lo que hace avanzar la cola al turno siguiente.
_activo = corriendo or encargada
_en_cola = seguido and st.session_state.get("_pista", 0) + 1 < c.count(elegida)
_cada = 1 if (_activo or _en_cola) else None
with CHAT:
    st.fragment(run_every=_cada)(_pintar)()

if _activo and not c.running(elegida) and not c.pending():
    # Un fragmento no puede reevaluar su propio decorador: hace falta una
    # ejecución completa del script para que run_every pase a None
    st.rerun()
