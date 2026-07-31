"""Lo que comparten las páginas: lectura de resultados, canal y veredicto.

Todo el trabajo de entrada y salida vive acá y va cacheado. La interfaz **no
mide nada** ni carga modelos: lee lo que dejaron los barridos y lo que el
simulador publica en Redis.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

HISTORICOS = Path("benchmarks")
CONFIG = Path("config")

# Lo recién medido, antes de versionarlo con `make save`
RESULTADOS_TRANSCRIPTOR = Path("data/benchmark.json")
RESULTADOS_VOZ = Path("data/benchmark-voz.json")
RESULTADOS_CEREBRO = Path("data/benchmark-cerebro.json")


def ultimas_mediciones(patron: str) -> list[Path]:
    """Las mediciones guardadas, de la más nueva a la más vieja.

    Se versionan a propósito en benchmarks/, así que la interfaz tiene que
    dejar mirarlas todas y no solo la última.
    """
    return sorted(HISTORICOS.glob(patron), reverse=True)


def elegir_medicion(reciente: Path, patron: str) -> Path | None:
    """Selector de qué medición mirar: la recién hecha o cualquier guardada."""
    opciones = ultimas_mediciones(patron)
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
def _texto(ruta: str, _mtime: float) -> str:
    """El mtime entra en la clave: tocar el fichero invalida la caché solo."""
    return Path(ruta).read_text(encoding="utf-8")


def leer(origen: Path, parser):
    """Parsea un fichero de resultados, sin releerlo en cada movimiento de slider."""
    import json

    return parser(json.loads(_texto(str(origen), origen.stat().st_mtime)))


@st.cache_resource(ttl=300)
def _conexion():
    """La conexión a Redis, una por servidor y no una nueva en cada refresco."""
    from fluent_speak.channel import _client

    return _client()


def canal():
    """El canal, construido de nuevo en cada ejecución sobre la conexión cacheada.

    Lo que se cachea es la conexión, no el objeto. Cachear el `Channel` entero
    guardaba una instancia de la **clase vieja**: al tocar `channel.py` la
    página seguía usando el objeto anterior y fallaba con AttributeError hasta
    reiniciar el contenedor. Construirlo es gratis; la conexión no.
    """
    from fluent_speak.channel import Channel

    return Channel(_conexion())


# ── Qué está puesto de verdad ───────────────────────────────────────


@dataclass(frozen=True)
class Puesto:
    """Lo que hay en config/, que no siempre es lo que elige la regla."""

    etiqueta: str
    detalle: str


def puesto_transcriptor() -> Puesto:
    from fluent_speak.transcriber import TranscriberConfig

    c = TranscriberConfig.load(CONFIG / "transcriber.toml")
    return Puesto(f"{c.model} · {c.device} · {c.compute_type}", f"idioma {c.language}")


def puesto_voz() -> Puesto:
    from fluent_speak.voice import VoiceConfig

    c = VoiceConfig.load(CONFIG / "voice.toml")
    nombre = Path(c.voice).stem if "/" in c.voice else c.voice
    return Puesto(f"{c.engine} · {nombre}", f"velocidad {c.speed}")


def puesto_cerebro() -> Puesto:
    from fluent_speak.brain import BrainConfig

    c = BrainConfig.load(CONFIG / "brain.toml")
    return Puesto(c.model, f"{c.engine}, recuerda {c.history_turns} turnos")


def veredicto(regla: str | None, motivo: str, puesto: Puesto, porque: str = "") -> None:
    """Muestra siempre las dos cosas: qué elige la regla y qué está puesto.

    Separarlas es deliberado. En dos de las tres cajas se desobedeció la regla a
    conciencia, y esconderlo detrás de un trofeo verde haría que la pantalla
    dijera lo contrario de lo que el proyecto sostiene.
    """
    coinciden = bool(regla) and regla in puesto.etiqueta

    if coinciden:
        st.success(f"**Lo que está puesto es lo que elige la regla** — {motivo}", icon="🏆")
        return

    izquierda, derecha = st.columns(2)
    with izquierda:
        st.info(f"**La regla elige** · {regla or 'nada'}\n\n{motivo}", icon="🏆")
    with derecha:
        st.warning(
            f"**Lo que está puesto** · {puesto.etiqueta}\n\n"
            f"{porque or 'Ver RESULTS.md para el porqué.'}",
            icon="📌",
        )


def criterio(titulo: str, cambiado: bool, cuerpo) -> None:
    """Los sliders de umbral, pegados al veredicto y no sueltos en el sidebar.

    Con el valor visible en la cabecera aunque esté plegado: un criterio
    cambiado no puede ser invisible, porque entonces la tabla ordenada bajo un
    criterio inventado parece la verdad.
    """
    marca = " ⚠️ cambiado por vos" if cambiado else " (el de la regla)"
    with st.expander(f"Criterio: {titulo}{marca}", expanded=cambiado):
        cuerpo()


def recordado(clave: str, por_defecto):
    """Devuelve el valor de un widget y hace que sobreviva al cambio de página.

    Streamlit tira el estado de los widgets que no se pintaron en la ejecución
    anterior; devolvérselo a sí mismo es lo que evita que un umbral se resetee
    cuando volvés a la página.
    """
    st.session_state.setdefault(clave, por_defecto)
    st.session_state[clave] = st.session_state[clave]
    return st.session_state[clave]


# ── Diferencias palabra a palabra ───────────────────────────────────


def diff_palabras(dicho: str, oido: str) -> str:
    """Marca solo lo que cambió al pasar por la voz y el transcriptor.

    Repetir la frase entera obliga a cazar a ojo la palabra distinta. Lo que
    interesa es esa palabra, no la frase.
    """
    from fluent_speak.benchmark.wer import normalize

    a, b = dicho.split(), oido.split()
    comparador = difflib.SequenceMatcher(None, [normalize(p) for p in a], [normalize(p) for p in b])

    partes: list[str] = []
    for etiqueta, i1, i2, j1, j2 in comparador.get_opcodes():
        if etiqueta == "equal":
            partes.append(" ".join(b[j1:j2]))
        elif etiqueta == "delete":
            partes.append(f"~~{' '.join(a[i1:i2])}~~")
        elif etiqueta == "insert":
            partes.append(f"**{' '.join(b[j1:j2])}**")
        else:
            partes.append(f"~~{' '.join(a[i1:i2])}~~ **{' '.join(b[j1:j2])}**")
    return " ".join(p for p in partes if p)


def ayuda(texto: str) -> None:
    """Un bloque de 'qué mide cada columna', plegado."""
    with st.expander("Qué mide cada columna"):
        st.markdown(texto)
