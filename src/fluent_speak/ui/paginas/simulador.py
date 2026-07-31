"""Two agents talking to each other, live.

The page loads no model at all: it requests the conversation over Redis and the
simulator — which lives in another process, with the GPU — picks it up and keeps
publishing the turns. Here they are only read.
"""

import base64
import html
import re

import pandas as pd
import streamlit as st

from fluent_speak.simulator import PROFILES
from fluent_speak.ui.comun import channel, word_diff

CUSTOM_PROFILE = "Escribir el mío"

# The default profiles carry a **conflicting goal**, not just a character. Two
# different temperaments converge anyway after a while; two incompatible goals
# are what keep a long conversation going.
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


def _profile_picker(name: str, column, default_: str, written: str) -> str:
    """One profile from the list, or the one you write yourself."""
    chosen = column.selectbox(
        f"Perfil de {name}",
        [*PROFILES, CUSTOM_PROFILE],
        index=list(PROFILES).index(default_),
        key=f"perfil-{name}",
    )
    if chosen == CUSTOM_PROFILE:
        return column.text_area(f"Cómo es {name}", written, height=150)
    column.caption(PROFILES[chosen])
    return f"Te llamás {name}. {PROFILES[chosen]}"


# The listing shows the numbers `finish()` stored when the conversation closed.
# One still going has none of them, hence the dash instead of a misleading zero.
def _secs(value) -> str:
    return f"{value:.1f}s" if value else "—"


def _pct(value, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if value is not None else "—"


def _drift(values) -> str:
    """Whether the second half is understood worse than the first."""
    if not values or len(values) < 4:
        return "—"
    half = len(values) // 2
    first = sum(values[:half]) / half
    second = sum(values[half:]) / (len(values) - half)
    return "📈 sube" if second > first * 1.5 else "estable"


# No page title and no explanatory blurb on purpose: the two panels below —Chat
# and Conversaciones— already say what this is, and the header was eating the top
# of the screen on every load. It crept back in during the translation; it stays out.

# Blue to start, red to stop. Streamlit only ships one accent colour (`primary`),
# so the two buttons are painted by their `key`, which it turns into a
# `st-key-<key>` class on the wrapper.
st.markdown(
    """
    <style>
      .st-key-arrancar button, .st-key-parar button { border: none; color: #fff; }
      .st-key-arrancar button { background: #1f6feb; }
      .st-key-arrancar button:hover { background: #1a5fd0; color: #fff; }
      .st-key-parar button { background: #d43f3f; }
      .st-key-parar button:hover { background: #b93333; color: #fff; }
      .st-key-parar button:disabled { background: #6b4040; color: #ffffff88; }

      /* Starting one and looking at the old ones are two different jobs, so
         they are two panels: lifted off the page background and with real air
         between them, not two boxes stuck together. */
      /* Barely off the page: the border does most of the work. The theme tone
         (#262730, the sidebar's) turned them into two slabs and the fields
         inside them disappeared. */
      .st-key-panel-nueva, .st-key-panel-lista, .st-key-panel-chat {
        background: #181b22;
        border-color: #ffffff1f;
        border-radius: .6rem;
        /* Streamlit's bordered container brings almost none, and the content
           ended up glued to the edges. */
        padding: 1.25rem 1.25rem 1rem;
      }
      /* Header and footer marked off by a hairline, so each panel reads as a
         titled block with its action at the bottom. */
      .st-key-panel-nueva h5, .st-key-panel-lista h5, .st-key-panel-chat h5 {
        border-bottom: 1px solid #ffffff1f;
        padding-bottom: .6rem;
        margin-bottom: 1rem;
      }
      /* Streamlit hangs an anchor link off every heading. On a panel title it is
         noise: there is nothing to link to. */
      .st-key-panel-nueva h5 a, .st-key-panel-lista h5 a,
      .st-key-panel-chat h5 a { display: none; }
      .st-key-pie-nueva {
        border-top: 1px solid #ffffff1f;
        padding-top: 1rem;
        margin-top: 1rem;
      }
      /* The table's header row is its footer's counterpart: a rule under the
         column names is what makes the rows below read as rows. */
      .st-key-cab-lista { border-bottom: 1px solid #ffffff1f; padding-bottom: .2rem; }

      /* The gap belongs to the panel above: it is the one pushing the list away,
         not the list pulling back from it. */
      .st-key-panel-nueva { margin-bottom: 2rem; }

      /* The prompt is the row's name, so it starts on the left; Streamlit
         centres button text, which made the column look like a stack of buttons
         rather than a table. Every other column is a number, and numbers read
         better centred under their heading. */
      [class*="st-key-go-"] button { justify-content: flex-start; text-align: left; }
      /* The button wraps its label in two more flex boxes of its own, both
         centring; aligning only the button leaves the text in the middle. */
      [class*="st-key-go-"] button > div,
      [class*="st-key-go-"] button > div > span { justify-content: flex-start; }
      /* The thread, WhatsApp-style: each speaker on their own side, tight
         bubbles, and the metadata small enough not to compete with what was
         said. */
      .fs-row { display: flex; margin: .12rem 0; }
      /* Turn zero: neither of the two said it, so it is neither left nor right */
      .fs-open {
        margin: 0 auto .8rem; max-width: 88%; text-align: center;
        background: #ffffff0d; border: 1px solid #ffffff1a; border-radius: .6rem;
        padding: .5rem .8rem; font-size: .85rem; line-height: 1.35; white-space: pre-wrap;
      }
      .fs-open-tag {
        font-size: .68rem; text-transform: uppercase; letter-spacing: .04em;
        opacity: .45; margin-bottom: .25rem;
      }
      /* The per-turn expander is a detail, not a section: it gets no more room
         than the bubble it hangs off. */
      .fs-row + div [data-testid="stExpander"] { margin: -.1rem 0 .35rem; }
      [data-testid="stExpander"] summary p { font-size: .74rem; opacity: .55; }
      .fs-a { justify-content: flex-start; }
      .fs-b { justify-content: flex-end; }
      .fs-bubble {
        max-width: 78%;
        padding: .45rem .7rem .4rem;
        border-radius: .85rem;
        background: #23272f;
        font-size: .89rem;
        line-height: 1.38;
      }
      .fs-a .fs-bubble { border-top-left-radius: .2rem; }
      .fs-b .fs-bubble { background: #1e3a32; border-top-right-radius: .2rem; }
      .fs-meta { font-size: .7rem; opacity: .5; margin-bottom: .1rem; }
      .fs-heard {
        font-size: .7rem; opacity: .5; margin-top: .35rem;
        border-top: 1px solid #ffffff14; padding-top: .25rem;
      }
      .fs-heard s { opacity: .7; }

      .st-key-panel-lista [data-testid="stCaptionContainer"] { text-align: center; }
      .st-key-panel-lista [data-testid="stColumn"]:first-child
        [data-testid="stCaptionContainer"] { text-align: left; }
    </style>
    """,
    unsafe_allow_html=True,
)

c = channel()
if not c.available:
    st.error(
        "Falta el canal. El simulador publica los turnos en Redis y esta página los lee. "
        "Levantalo con `docker compose up -d redis`.",
        icon="🔌",
    )
    st.stop()


# ── Which conversation am I looking at ──────────────────────────────

c.sweep()  # in case one was left half-deleted by a previous session
# And close the ones left as "running" with nobody running them: otherwise the
# channel thinks it is busy and refuses to start any new one
if rescued := c.rescue_stale():
    st.warning(
        f"Cerré {len(rescued)} conversación(es) que habían quedado a medias porque "
        "el simulador se reinició. Ya podés arrancar otra.",
        icon="🧹",
    )
saved = c.conversations()
chosen = st.session_state.get("conv")
if chosen not in {x["id"] for x in saved}:
    chosen = c.current() or (saved[0]["id"] if saved else None)
    st.session_state["conv"] = chosen


def _forget_viewed() -> None:
    for clave in ("turnos_vistos", "audios", "_mirando", "_pista", "_pista_desde", "_last_state"):
        st.session_state.pop(clave, None)


# Conversations and the launch form on the left, the thread on the right: what
# you do comes first, what they say takes the space. The left column is the
# narrower of the two, but not by much — it holds the whole form and the
# profiles, and those have to be readable.
busy_now = c.busy()
LISTA, CHAT = st.columns([1.25, 2], gap="medium")

# The thread is a panel too, in the same key as the two on the left, so the page
# reads as three blocks and not as a framed column beside a bare one. Its body is
# filled further down, by the fragment that repaints itself.
PANEL_CHAT = CHAT.container(border=True, key="panel-chat")
PANEL_CHAT.markdown("##### Chat")
CUERPO_CHAT = PANEL_CHAT.container()

# No heading over the column: each panel carries its own, so the two of them read
# as two separate things and not as one section split in half.
#
# The launch panel goes above the list, but its code lives further down —it needs
# `running` and `queued`, which are worked out later. Reserving the slot with a
# container is what lets it be drawn up here without moving the block and
# reshuffling what depends on what.
PANEL = LISTA.container()
LISTADO = LISTA.container()

with LISTADO, st.container(border=True, key="panel-lista"):
    st.markdown("##### Listado de conversaciones")
    # No "Nueva conversación" button: the panel above is always there, so
    # starting one *is* the new conversation. Iniciar clears the opening and the
    # turns already on screen, which is all that button ever did.
    #
    # A table: the prompt it started from and what came out of it. The numbers
    # are the ones `finish()` left in the state when the conversation closed, so
    # one still running shows dashes until it does. The prompt is the clickable
    # part — one row, one conversation.
    if not saved:
        st.caption("Ninguna todavía.")
    else:
        COLS = [6, 1.4, 1.6, 1.2, 1.4, 1.4, 1.4, 1]
        head = st.container(key="cab-lista")
        for col, name in zip(
            head.columns(COLS, vertical_alignment="bottom"),
            ("Prompt", "Iter.", "Típico", "Peor", "Se pierde", "Se repiten", "Deriva", ""),
            strict=True,
        ):
            col.caption(name)

        for conv in saved:
            ident = conv["id"]
            cells = st.columns(COLS, vertical_alignment="center")
            what, many, typ, worst, lost, again, drift_col, bin_col = cells

            label = (conv.get("opening") or "sin apertura").strip().replace("\n", " ")[:34]
            if what.button(
                f"**{label}**" if ident == chosen else label,
                key=f"go-{ident}",
                width="stretch",
                type="tertiary",
                help=ident,
            ):
                st.session_state["conv"] = ident
                _forget_viewed()
                st.rerun()

            many.caption(str(conv.get("turnos_dados", 0)))
            typ.caption(_secs(conv.get("median_turn_s")))
            worst.caption(_secs(conv.get("worst_turn_s")))
            lost.caption(_pct(conv.get("mean_wer")))
            again.caption(_pct(conv.get("repetition"), 0))
            drift_col.caption(_drift(conv.get("drift")))

            if bin_col.button("🗑", key=f"borrar-{ident}", help="Eliminar esta"):
                c.delete(ident)
                st.session_state.pop("conv", None)
                _forget_viewed()
                st.rerun()

# ── Requesting a conversation ───────────────────────────────────────

running = c.running(chosen)
queued = c.state(chosen).get("state") == "queued"

stopping = c.state(chosen).get("state") == "stopping"

# A plain bordered container and not `st.form`. The form only bought submitting
# with Enter, and it cost the layout: every widget inside one is frozen until
# submit, so "Escuchar seguido" —which has to take effect while they talk— could
# not sit next to Turnos, and the fields ended up scattered above and below the
# box. Out of the form they all commit on their own and the block reads in the
# order you fill it: what you say, how long for, and then arrancar or parar.
with PANEL, st.container(border=True, key="panel-nueva"):
    st.markdown("##### Nueva conversación")
    opening = st.text_area(
        "Decile algo para empezar",
        height=120,
        placeholder="se me cayó el deploy y no sé por dónde mirar",
        disabled=running or queued,
        key="apertura",
    )
    how_many, listen = st.columns(2, vertical_alignment="bottom")
    turns = how_many.number_input(
        "Iteraciones",
        0,
        2000,
        20,
        step=2,
        disabled=running or queued,
        help="Cuántas intervenciones en total, contando a los dos. **Cero es sin "
        "límite**: siguen hasta que les des a Parar. A unos cuatro segundos cada una, "
        "cien son casi siete minutos.",
    )
    continuous = (
        listen.selectbox(
            "Reproducir automáticamente",
            ("Sí", "No"),
            index=0,
            help="Reproduce lo que dicen uno detrás de otro, sin que tengas que darle "
            "al play. Lo que vaya llegando se encola solo.",
        )
        == "Sí"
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
        # One below the other: in a narrow column, two side by side are unreadable
        persona_a = _profile_picker("Ana", st, "El que inventa ejemplos", PERSONA_A)
        voz_a = st.text_input("Voz de Ana", "es-AR-ElenaNeural")
        st.divider()
        persona_b = _profile_picker("Beto", st, "El que quiere cerrar", PERSONA_B)
        voz_b = st.text_input("Voz de Beto", "es-AR-TomasNeural")
        st.divider()
        nudge = st.number_input(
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
        model = st.text_input(
            "Modelo para los dos", "", placeholder="por defecto, el de config/brain.toml"
        )

    # One button, not two. While something is running the only thing you can do
    # is stop it, so the same button turns into the red one instead of sitting
    # there greyed out beside a Detener that was greyed out most of the time.
    # The colours come from the CSS above, keyed by the button's `key`: Streamlit
    # only offers its own primary colour, and here they have to differ.
    pie_nueva = st.container(key="pie-nueva")
    if busy_now:
        start_clicked = False
        stop_clicked = pie_nueva.button(
            "Deteniendo…" if stopping else "Detener conversación",
            key="parar",
            width="stretch",
            disabled=stopping,
        )
    else:
        stop_clicked = False
        start_clicked = pie_nueva.button("Iniciar conversación", key="arrancar", width="stretch")

if start_clicked:
    if not opening.strip():
        LISTA.warning("Escribile algo para empezar.")
    elif not c.request(
        {
            "opening": opening,
            "turns": turns,
            "model": model,
            "voz_a": voz_a,
            "voz_b": voz_b,
            "persona_a": persona_a,
            "persona_b": persona_b,
            "nudge": nudge,
            "frase_final": frase_final,
        }
    ):
        LISTA.warning("Ya hay una en marcha. Esperá a que termine o pará esa.")
    else:
        # Start from scratch: forget the turns of the previous one, empty the
        # opening box and jump to the one just queued. Without that jump the
        # selection stayed on the previous conversation —still in the list— and
        # starting one looked like it had done nothing.
        _forget_viewed()
        st.session_state.pop("apertura", None)
        st.session_state["conv"] = c.current()
        st.rerun()

if stop_clicked:
    c.ask_stop(chosen)
    if not c.alive():
        # Nobody is running it: stopping it means closing it, not waiting for it
        # to find out
        c.finish({"error": "parada a mano"}, chosen)
    st.rerun()


def _resync_if_state_changed() -> None:
    """Force a full rerun on every change of state, not only when it ends.

    The fragment repaints the thread by itself, but the controls, the mark in
    the list and the form are drawn by the main script, which only runs again
    on a full rerun. Without this the thread said "En marcha" while the list
    still showed ⏳ and Arrancar stayed enabled — which is exactly what made
    starting and stopping feel broken.
    """
    now = c.state(chosen).get("state") or "—"
    if st.session_state.get("_last_state") != now:
        # Stored before asking for the rerun: otherwise the next pass sees the
        # same difference again and the page reruns in a loop
        st.session_state["_last_state"] = now
        st.rerun(scope="app")


# ── The thread ──────────────────────────────────────────────────────


def _paint() -> None:
    # The controls above (Arrancar / Parar / Nueva) are drawn by the main script,
    # which only runs on a full rerun. This fragment refreshes on its own, so
    # when a conversation ends the thread shows it within a second while the form
    # stays disabled until the user happens to click something. Asking for an
    # app-scoped rerun the moment the active state flips is what keeps the two in
    # sync — it is the whole reason start/stop/restart felt broken.
    _resync_if_state_changed()

    from fluent_speak.simulator import Turn, summarize

    state = c.state(chosen)
    seen: list = st.session_state.setdefault("turnos_vistos", [])
    audios: dict = st.session_state.setdefault("audios", {})

    # Switching conversation in the selector must not mix the turns of one with
    # those of another
    if st.session_state.get("_mirando") != chosen:
        st.session_state["_mirando"] = chosen
        seen.clear()
        audios.clear()

    # If the list shrank, a new conversation was started
    if c.count(chosen) < len(seen):
        seen.clear()
        audios.clear()

    # Only what is new: pulling all twenty turns with their audio on every
    # refresh meant megabytes per poll, and it fell over with the voices that
    # return WAV
    for raw in c.turns(desde=len(seen), ident=chosen):
        turn = Turn(**raw)
        if turn.audio_b64:
            audios[turn.number] = (base64.b64decode(turn.audio_b64), turn.audio_format)
        turn.audio_b64 = ""
        seen.append(turn)

    # The audio kept in memory is bounded too: in an unlimited conversation,
    # keeping every byte of the session does not end well
    if len(audios) > 60:
        for number in sorted(audios)[:-60]:
            audios.pop(number, None)

    if state.get("state") == "queued":
        st.info("Encargada. Esperando a que el simulador la levante…", icon="⏳")
        if not c.pending():
            st.caption("Ya la tomó alguien.")
        else:
            st.caption(
                "Si tarda, fijate que el servicio esté corriendo: `docker compose up -d simulador`"
            )
        return

    if not seen:
        st.info("Todavía no hablaron. Tirales una frase y mirá qué hacen.")
        return

    summary = summarize(seen)

    # Status and metrics on a single line of small text. Four `st.metric` cards
    # ate half the screen to say four numbers, and what has to dominate here is
    # the chat.
    cap = state.get("turns") or 0
    if state.get("state") == "stopping":
        mark = f"⏹ <b>Parando</b> · termina el turno {len(seen)} y cierra"
    elif state.get("state") == "running":
        of_how_many = f" de {cap}" if cap else " · sin límite"
        mark = f"⏺ <b>En marcha</b> · turno {len(seen)}{of_how_many}"
    else:
        mark = f"✓ <b>Terminada</b> · {len(seen)} turnos"

    if summary.turns:
        drift_label = "📈 va empeorando" if summary.drifting else "estable"
        st.markdown(
            f"<div style='font-size:0.82rem;opacity:.75;margin:-.4rem 0 .4rem'>{mark}"
            f" &nbsp;·&nbsp; turno típico <b>{summary.median_turn_s:.1f}s</b>"
            f" &nbsp;·&nbsp; peor <b>{summary.worst_turn_s:.1f}s</b>"
            f" &nbsp;·&nbsp; se pierde al oír <b>{summary.mean_wer:.1%}</b>"
            f" &nbsp;·&nbsp; se repiten <b>{summary.repetition:.0%}</b>"
            f" &nbsp;·&nbsp; {drift_label}</div>",
            unsafe_allow_html=True,
        )
        if summary.drifting:
            st.caption(
                "⚠️ La segunda mitad se entiende peor que la primera: un malentendido "
                "temprano se está arrastrando al resto de la charla."
            )
    else:
        st.caption(mark, unsafe_allow_html=True)

    # The player is always there. With automatic playback it chains the turns on
    # its own; without it, it stays on the last one and waits for you to press
    # play — but the control does not disappear, which was confusing.
    _chained_player(seen, audios, auto=continuous)

    with st.container(height=680, border=True):
        # The opening goes inside the thread, at the top: it is turn zero, and
        # reading the conversation without it you cannot tell where it came from
        if opening_text := state.get("opening"):
            st.markdown(
                '<div class="fs-open"><div class="fs-open-tag">Tu frase de apertura</div>'
                f"{html.escape(opening_text)}</div>",
                unsafe_allow_html=True,
            )
        for turn in seen:
            _turn_bubble(turn, audios.get(turn.number), state, mudo=continuous)

    if summary.turns > 2 and state.get("state") != "running":
        # Folded away: it is worth a look once, at the end, and open by default it
        # pushed the last turns off the screen every time.
        with st.expander("¿Se acumula el error?", expanded=False):
            st.caption("Cada punto es un turno. Si la línea sube, la charla se va degradando.")
            st.line_chart(
                pd.DataFrame({"se perdió": summary.drift}, index=range(1, summary.turns + 1))
            )


def _chained_player(seen: list, audios: dict, auto: bool = True) -> None:
    """Chain the turns through a single player, without an iframe.

    This can NOT live in a custom HTML component, which is where it used to be:
    components are drawn inside an iframe, and the browser only lets audio play
    without explicit permission in the document where a click happened. The click
    on "Arrancar" happens on the page, not inside the iframe, so in there the
    audio stayed mute forever.

    With `st.audio` the player belongs to the main document, inherits that
    permission and plays. The chaining is done in Python: it knows how long each
    turn lasts, so it knows when the next one is due.
    """
    import time

    tracks = [t for t in seen if t.number in audios]
    if not tracks:
        return

    if not auto:
        # No chaining: it sits on the last turn and waits to be pressed
        last = tracks[-1]
        blob, audio_format = audios[last.number]
        st.caption(f"⏸ último turno {last.number} · {last.actor}")
        st.audio(blob, format=f"audio/{audio_format}")
        return

    index = st.session_state.get("_pista", 0)
    desde = st.session_state.get("_pista_desde")
    if desde is None:
        st.session_state["_pista_desde"] = desde = time.monotonic()

    # Did the one playing finish? Then the next one goes
    while index < len(tracks) - 1:
        duration = tracks[index].audio_s or 4.0
        if time.monotonic() - desde < duration:
            break
        index += 1
        desde = time.monotonic()
    st.session_state["_pista"] = index
    st.session_state["_pista_desde"] = desde

    current = tracks[index]
    blob, audio_format = audios[current.number]
    remaining = len(tracks) - index - 1
    st.caption(
        f"▶ sonando el turno {current.number} · {current.actor}"
        + (f"  ·  {remaining} en cola" if remaining else "  ·  al día")
    )
    # The same bytes in the same place: Streamlit reuses the element and the
    # audio keeps playing across refreshes. It is only rebuilt when the turn
    # changes.
    st.audio(blob, format=f"audio/{audio_format}", autoplay=True)


def _diff_html(said: str, heard: str) -> str:
    """`word_diff` speaks markdown; inside a bubble of raw HTML it has to be HTML."""
    safe = html.escape(word_diff(said, heard))
    safe = re.sub(r"~~(.+?)~~", r"<s>\1</s>", safe)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)


def _turn_bubble(turn, audio, state, mudo: bool = False) -> None:
    """One turn as a chat bubble, the two speakers on opposite sides.

    Written as HTML rather than with `st.chat_message`: that one always lands on
    the left with its avatar and a good chunk of padding, and twenty of them made
    the thread enormous. What used to be a per-turn bar chart of think/speak/hear
    is gone — the same numbers are in the line above the thread and in the table,
    and folded into every turn they were what made it unreadable.
    """
    is_first = turn.actor == state.get("a", "Ana")
    side = "a" if is_first else "b"

    if not turn.said.strip():
        st.warning(f"{turn.actor} no contestó nada. La conversación se corta acá.")
        return

    st.markdown(
        f'<div class="fs-row fs-{side}">'
        f'<div class="fs-bubble">'
        f'<div class="fs-meta">{html.escape(turn.actor)} · {turn.number} · '
        f"{turn.total_s:.1f}s</div>"
        f"<div>{html.escape(turn.said)}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # Whether it arrived whole travels with the timings, folded away: it is the
    # detail of the turn, and out in the open it doubled the height of every one
    other = "Beto" if is_first else "Ana"
    with st.expander("Cuánto tardó cada parte"):
        st.bar_chart(
            pd.DataFrame({"segundos": [turn.think_s, turn.speak_s, turn.listen_s]}),
            y="segundos",
            horizontal=True,
        )
        if turn.wer > 0:
            st.markdown(
                f'<div class="fs-heard">{other} oyó: '
                f"{_diff_html(turn.said, turn.understood)} · "
                f"se perdió el {turn.wer:.1%}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption(f"{other} lo oyó entero, sin perder nada.")

    # With automatic playback the audio is handled by the player above the
    # thread; twenty players redrawing themselves every second add nothing
    if audio and not mudo:
        st.audio(audio[0], format=f"audio/{audio[1]}")


# The auto-refresh turns itself off when there is nothing left to wait for:
# hammering Redis every two seconds forever makes no sense.
# With "escuchar seguido" it has to keep refreshing even after the conversation
# has ended: the refresh is what advances the queue to the next turn.
was_active = running or queued
_activo = was_active
_en_cola = continuous and st.session_state.get("_pista", 0) + 1 < c.count(chosen)
_cada = 1 if (_activo or _en_cola) else None
with CUERPO_CHAT:
    st.fragment(run_every=_cada)(_paint)()

if _activo and not c.running(chosen) and not c.pending():
    # A fragment cannot re-evaluate its own decorator: a full run of the script
    # is needed for run_every to become None
    st.rerun()
