"""What this is, and what ended up installed in each box.

This is the screen that was missing: the interface used to show numbers without
ever saying what is installed or why the sidebar starts at box 2.
"""

import streamlit as st

from fluent_speak.ui.comun import installed_brain, installed_transcriber, installed_voice

st.title("Cuatro cajas, y lo que quedó puesto en cada una")
st.caption(
    "Ninguna caja sabe que las otras existen. Cada una se eligió midiendo, no a ojo: "
    "entrá a cualquiera para ver contra qué se comparó y por qué ganó la que ganó."
)

st.code(
    """
┌─ CAJA 1: grabador ──────────────┐     ┌─ CAJA 2: transcriptor ─┐
│  abre el micrófono              │     │                        │
│  detecta cuándo hablás          │ ──> │  audio  ──>  texto     │
│  corta cuando te callás         │     │                        │
│  descarta lo que no sea tu voz  │     │  sin estado            │
└─────────────────────────────────┘     └───────────┬────────────┘
          todavía no existe                         v
                                        ┌─ CAJA 4: cerebro ──────┐
                                        │  texto  ──>  texto     │
                                        │  con memoria propia    │
                                        └───────────┬────────────┘
                                                    v
                                        ┌─ CAJA 3: voz ──────────┐
                                        │  texto  ──>  audio     │
                                        └────────────────────────┘
""",
    language=None,
)

st.subheader("Lo que hay instalado")

filas = [
    ("Caja 1 · grabador", "—", "todavía no existe", None),
    ("Caja 2 · transcriptor", installed_transcriber().label, "2,0% de error", "transcriptor"),
    ("Caja 4 · cerebro", installed_brain().label, "0,75s a la primera frase", "cerebro"),
    ("Caja 3 · voz", installed_voice().label, "1,4% de WER de vuelta", "voz"),
]

for caja, que, cuanto, target in filas:
    col1, col2, col3, col4 = st.columns([2.2, 3, 2, 1])
    col1.markdown(f"**{caja}**")
    col2.code(que, language=None)
    col3.markdown(cuanto)
    if target:
        col4.page_link(f"paginas/{target}.py", label="ver")

st.info(
    "En dos de las tres cajas **no** está puesto lo que elegiría la regla de decisión. "
    "No es un descuido: cada página muestra las dos cosas y explica por qué se le "
    "desobedeció. El detalle largo está en `RESULTS.md`.",
    icon="📌",
)
