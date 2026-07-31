"""What this is, and what ended up installed in each module.

This is the screen that was missing: the interface used to show numbers without
ever saying what is installed or why the pipeline starts at the second stage.
"""

import streamlit as st

from fluent_speak.ui.comun import installed_brain, installed_transcriber, installed_voice

st.markdown(
    """
    <style>
      [data-testid="stMainBlockContainer"] h1 { font-size: 1.9rem; margin-bottom: .2rem; }

      /* Same panel language as the simulator: a titled card, lifted off the page
         by a hairline, so the app looks like one thing and not four pages that
         happen to share a sidebar. */
      [class*="st-key-tarjeta-"] {
        background: #181b22; border: 1px solid #ffffff1f; border-radius: .6rem;
        padding: 1rem 1.1rem .9rem; height: 100%;
      }
      [class*="st-key-tarjeta-"] h5 {
        border-bottom: 1px solid #ffffff1f; padding-bottom: .5rem; margin: 0 0 .7rem;
        font-size: .95rem;
      }
      [class*="st-key-tarjeta-"] h5 a { display: none; }
      /* The module that does not exist yet is drawn as an outline */
      .st-key-tarjeta-captura { border-style: dashed; opacity: .6; }

      .fs-elegido { font-size: 1.05rem; font-weight: 600; line-height: 1.3; }
      .fs-cifra { font-size: .8rem; opacity: .6; margin-top: .15rem; }
      .fs-flujo {
        font-size: .8rem; opacity: .5; letter-spacing: .02em; margin: .3rem 0 1.4rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Cuatro módulos, y lo que quedó puesto en cada uno")
st.caption(
    "Ningún módulo sabe que los otros existen. Cada uno se eligió midiendo, no a ojo: "
    "entrá a cualquiera para ver contra qué se comparó y por qué ganó el que ganó."
)
st.markdown(
    '<div class="fs-flujo">CAPTURA → TRANSCRIPCIÓN → RAZONAMIENTO → SÍNTESIS DE VOZ</div>',
    unsafe_allow_html=True,
)

# In the order the audio actually travels, which is not the order they were built
MODULOS = [
    {
        "clave": "captura",
        "titulo": "Captura",
        "hace": "Abre el micrófono, corta cuando te callás y descarta lo que no sea tu voz.",
        "elegido": "Sin construir",
        "cifra": "es el único que toca hardware",
        "destino": None,
    },
    {
        "clave": "stt",
        "titulo": "Transcripción · STT",
        "hace": "Audio a texto. Sin estado y sin hardware, así que se prueba con ficheros.",
        "elegido": installed_transcriber().label,
        "cifra": "2,0% de error sobre habla real",
        "destino": "transcriptor",
    },
    {
        "clave": "llm",
        "titulo": "Razonamiento · LLM",
        "hace": "Texto a texto, con memoria propia de la conversación.",
        "elegido": installed_brain().label,
        "cifra": "0,75s hasta la primera frase",
        "destino": "cerebro",
    },
    {
        "clave": "tts",
        "titulo": "Síntesis de voz · TTS",
        "hace": "Texto a audio. Se mide por lo que se entiende al transcribirlo de vuelta.",
        "elegido": installed_voice().label,
        "cifra": "1,4% de WER de ida y vuelta",
        "destino": "voz",
    },
]

for fila in (MODULOS[:2], MODULOS[2:]):
    for col, mod in zip(st.columns(2, gap="medium"), fila, strict=True):
        with col, st.container(key=f"tarjeta-{mod['clave']}"):
            st.markdown(f"##### {mod['titulo']}")
            st.caption(mod["hace"])
            st.markdown(
                f'<div class="fs-elegido">{mod["elegido"]}</div>'
                f'<div class="fs-cifra">{mod["cifra"]}</div>',
                unsafe_allow_html=True,
            )
            if mod["destino"]:
                st.page_link(
                    f"paginas/{mod['destino']}.py",
                    label="Cómo se eligió",
                    icon=":material/arrow_forward:",
                )

st.info(
    "En dos de los tres módulos medidos **no** está puesto lo que elegiría la regla de "
    "decisión. No es un descuido: cada página muestra las dos cosas y explica por qué se "
    "le desobedeció. El detalle largo está en `RESULTS.md`.",
    icon="📌",
)
