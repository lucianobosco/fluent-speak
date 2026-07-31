"""What the pages share: reading results, the channel and the verdict widget.

All the input/output work lives here and is cached. The interface **measures
nothing** and loads no models: it reads what the sweeps left behind and what the
simulator publishes on Redis.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

ARCHIVE = Path("benchmarks")
CONFIG = Path("config")

# Freshly measured, before versioning it with `make save`
RESULTS_TRANSCRIBER = Path("data/benchmark.json")
RESULTS_VOICE = Path("data/benchmark-voz.json")
RESULTS_BRAIN = Path("data/benchmark-cerebro.json")


def saved_measurements(patron: str) -> list[Path]:
    """The saved measurements, newest first.

    They are versioned in benchmarks/ on purpose, so the interface has to let
    you look at all of them and not only at the latest one.
    """
    return sorted(ARCHIVE.glob(patron), reverse=True)


def pick_measurement(reciente: Path, patron: str) -> Path | None:
    """Selector for which measurement to look at: the fresh one or any saved one."""
    opciones = saved_measurements(patron)
    if reciente.is_file() and reciente not in opciones:
        opciones.insert(0, reciente)
    if not opciones:
        return None
    if len(opciones) == 1:
        st.caption(f"Medición: `{opciones[0].name}`")
        return opciones[0]
    return st.selectbox(
        "Medición",
        opciones,
        format_func=lambda p: p.name,
        help="Cada barrido queda guardado. Podés comparar con los anteriores.",
    )


@st.cache_data(show_spinner=False)
def _read_text(ruta: str, _mtime: float) -> str:
    """The mtime is part of the key: touching the file invalidates only its cache entry."""
    return Path(ruta).read_text(encoding="utf-8")


def load_results(source: Path, parser):
    """Parse a results file, without re-reading it on every slider move."""
    import json

    return parser(json.loads(_read_text(str(source), source.stat().st_mtime)))


@st.cache_resource(ttl=300)
def _connection():
    """The Redis connection: one per server, not a new one on every refresh."""
    from fluent_speak.channel import _client

    return _client()


def channel():
    """The channel, rebuilt on every run on top of the cached connection.

    What gets cached is the connection, not the object. Caching the whole
    `Channel` kept an instance of the **old class** alive: touching
    `channel.py` left the page using the previous object, failing with
    AttributeError until the container was restarted. Building it is free; the
    connection is not.
    """
    from fluent_speak.channel import Channel

    return Channel(_connection())


# ── What is actually installed ──────────────────────────────────────


@dataclass(frozen=True)
class Installed:
    """What sits in config/, which is not always what the rule picks."""

    label: str
    detalle: str


def installed_transcriber() -> Installed:
    from fluent_speak.transcriber import TranscriberConfig

    c = TranscriberConfig.load(CONFIG / "transcriber.toml")
    return Installed(f"{c.model} · {c.device} · {c.compute_type}", f"idioma {c.language}")


def installed_voice() -> Installed:
    from fluent_speak.voice import VoiceConfig

    c = VoiceConfig.load(CONFIG / "voice.toml")
    name = Path(c.voice).stem if "/" in c.voice else c.voice
    return Installed(f"{c.engine} · {name}", f"velocidad {c.speed}")


def installed_brain() -> Installed:
    from fluent_speak.brain import BrainConfig

    c = BrainConfig.load(CONFIG / "brain.toml")
    return Installed(c.model, f"{c.engine}, recuerda {c.history_turns} turnos")


def page_style() -> None:
    """The look every measurement page shares.

    It lives here and not copied into each one so that the three benchmarks and
    the simulator read as the same application: same title size, same rules under
    the headings, same restraint with the space at the top.
    """
    st.markdown(
        """
        <style>
          [data-testid="stMainBlockContainer"] h1 {
            font-size: 1.9rem; margin-bottom: .2rem;
          }
          [data-testid="stMainBlockContainer"] h1 a,
          [data-testid="stMainBlockContainer"] h2 a,
          [data-testid="stMainBlockContainer"] h3 a { display: none; }
          /* Section headings with a rule under them, like the simulator's panels */
          [data-testid="stMainBlockContainer"] h3 {
            font-size: 1.05rem; margin: 2rem 0 .2rem;
            border-bottom: 1px solid #ffffff1f; padding-bottom: .5rem;
          }
          /* The threshold expanders are secondary: they should not shout louder
             than the verdict they sit next to */
          [data-testid="stExpander"] summary p { font-size: .82rem; opacity: .75; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def verdict(regla: str | None, reason: str, puesto: Installed, porque: str = "") -> None:
    """Always show both things: what the rule picks and what is installed.

    Keeping them apart is deliberate. In two of the three modules the rule was
    knowingly disobeyed, and hiding that behind a green trophy would make the
    screen say the opposite of what the project argues.
    """
    coinciden = bool(regla) and regla in puesto.label

    if coinciden:
        st.success(f"**Lo que está puesto es lo que elige la regla** — {reason}", icon="🏆")
        return

    left, right = st.columns(2)
    with left:
        st.info(f"**La regla elige** · {regla or 'nada'}\n\n{reason}", icon="🏆")
    with right:
        st.warning(
            f"**Lo que está puesto** · {puesto.label}\n\n"
            f"{porque or 'Ver RESULTS.md para el porqué.'}",
            icon="📌",
        )


def criterion(title: str, changed: bool, body) -> None:
    """The threshold sliders, next to the verdict instead of loose in the sidebar.

    With the value visible in the header even when collapsed: a criterion you
    changed cannot be invisible, because then a table sorted under a made-up
    criterion looks like the truth.
    """
    mark = " ⚠️ cambiado por vos" if changed else " (el de la regla)"
    with st.expander(f"Criterio: {title}{mark}", expanded=changed):
        body()


def remembered(clave: str, default_):
    """Return a widget's value and make it survive a page change.

    Streamlit throws away the state of widgets that were not painted on the
    previous run; handing the value back to itself is what keeps a threshold
    from resetting when you come back to the page.
    """
    st.session_state.setdefault(clave, default_)
    st.session_state[clave] = st.session_state[clave]
    return st.session_state[clave]


# ── Word-by-word differences ────────────────────────────────────────


def word_diff(said: str, ear: str) -> str:
    """Mark only what changed on the way through the voice and the transcriber.

    Repeating the whole phrase forces you to hunt for the odd word by eye. What
    matters is that word, not the phrase.
    """
    from fluent_speak.benchmark.wer import normalize

    a, b = said.split(), ear.split()
    comparador = difflib.SequenceMatcher(None, [normalize(p) for p in a], [normalize(p) for p in b])

    parts: list[str] = []
    for label, i1, i2, j1, j2 in comparador.get_opcodes():
        if label == "equal":
            parts.append(" ".join(b[j1:j2]))
        elif label == "delete":
            parts.append(f"~~{' '.join(a[i1:i2])}~~")
        elif label == "insert":
            parts.append(f"**{' '.join(b[j1:j2])}**")
        else:
            parts.append(f"~~{' '.join(a[i1:i2])}~~ **{' '.join(b[j1:j2])}**")
    return " ".join(p for p in parts if p)


def column_help(text: str) -> None:
    """A collapsed 'what each column measures' block."""
    with st.expander("Qué mide cada columna"):
        st.markdown(text)
