"""Qué es esto y qué quedó puesto en cada caja.

Es la pantalla que faltaba: la interfaz mostraba números sin decir nunca qué
hay instalado ni por qué el sidebar empieza en la caja 2.
"""

import streamlit as st

from fluent_speak.ui.comun import puesto_cerebro, puesto_transcriptor, puesto_voz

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
    ("Caja 2 · transcriptor", puesto_transcriptor().etiqueta, "2,0% de error", "transcriptor"),
    ("Caja 4 · cerebro", puesto_cerebro().etiqueta, "0,75s a la primera frase", "cerebro"),
    ("Caja 3 · voz", puesto_voz().etiqueta, "1,4% de WER de vuelta", "voz"),
]

for caja, que, cuanto, destino in filas:
    una, dos, tres, cuatro = st.columns([2.2, 3, 2, 1])
    una.markdown(f"**{caja}**")
    dos.code(que, language=None)
    tres.markdown(cuanto)
    if destino:
        cuatro.page_link(f"paginas/{destino}.py", label="ver")

st.info(
    "En dos de las tres cajas **no** está puesto lo que elegiría la regla de decisión. "
    "No es un descuido: cada página muestra las dos cosas y explica por qué se le "
    "desobedeció. El detalle largo está en `RESULTS.md`.",
    icon="📌",
)
