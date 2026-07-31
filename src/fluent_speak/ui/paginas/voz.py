"""Module 3: from text to audio."""

from pathlib import Path

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import voice_runner
from fluent_speak.ui.comun import (
    RESULTS_VOICE,
    column_help,
    criterion,
    installed_voice,
    load_results,
    page_style,
    pick_measurement,
    remembered,
    verdict,
)

page_style()
st.title("Síntesis de voz · de texto a audio")
st.caption(
    "Trece voces: todas las publicadas en es-AR, es-UY y es-ES por los dos motores que "
    "las tienen. Nada clonado."
)

source = pick_measurement(RESULTS_VOICE, "*-benchmark-voz-*.json")
if source is None:
    st.info("Todavía no hay resultados de voz. Ejecutá `make bench-voice`.")
    st.stop()

results = load_results(
    source, lambda c: [voice_runner.VoiceResult(**r) for r in c.get("resultados", [])]
)
valid = [r for r in results if not r.error]

cap = remembered("techo_voz", 0.05)
winner, reason = voice_runner.pick_winner(results, max_wer=cap)

verdict(
    winner.label if winner else None,
    reason,
    installed_voice(),
    porque=(
        "Tomás es el único primero en las dos mediciones, con y sin chuleta. La voz que "
        "elige la regla solo baja del techo **gracias** a la chuleta del transcriptor, y "
        "encima es castellana. Ver el aviso de abajo."
    ),
)


def _controles() -> None:
    st.slider(
        "Techo de WER de vuelta",
        0.01,
        0.30,
        step=0.01,
        key="techo_voz",
        help="Si el transcriptor no entiende la voz, una persona tampoco.",
    )
    if st.button("↺ volver al criterio de la regla (5%)", key="reset_voz"):
        st.session_state["techo_voz"] = 0.05
        st.rerun()


criterion(f"descartar por encima del {cap:.0%} de WER de vuelta", cap != 0.05, _controles)

st.error(
    "**Ojo: este número mide la tubería, no la voz.** Al transcriptor se le pasa de "
    "antemano una lista con el vocabulario del dominio, y esa chuleta le rescata palabras "
    "que la voz pronuncia mal. A Tomás no le cambia nada, porque no la necesita; a Elena "
    "la sube del 10,0% al 2,5%. Tu oído no lleva chuleta: si la voz dice *Baki TV Keri*, "
    "vos oís eso por mucho que Whisper lo recupere.",
    icon="⚠️",
)

column_help("""
**WER de vuelta** — Se le hace decir una frase que ya conocemos, ese audio se transcribe
con la caja 2 y se compara con el original. Si la máquina no la entiende, vos tampoco.
Lo que **no** te dice es si suena natural ni si levanta la entonación al preguntar: una
voz puede leer una pregunta planísima y sacar 0% igual.

**Inglés bien dicho** — Cuántos de los doce términos en inglés —*bucket*, *deploy*,
*pull request*, *tests*…— sobreviven al viaje. Es la columna que decide: hablando de
código no vas a decir otra cosa.

**Primer audio** — Cuándo empieza a sonar. Entre las voces de edge esto es tiempo de red
y no una propiedad de la voz: las siete están entre 0,29 y 0,31 s.
""")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Motor": r.engine,
                "Voz": Path(r.voice).stem if "/" in r.voice else r.voice,
                "WER de vuelta": r.wer,
                "Inglés": r.english_ratio,
                "Se le pierde": ", ".join(sorted(set(r.english_lost))),
                "Primer audio (s)": round(r.first_chunk_s, 2),
                "Veces tiempo real": round(r.speed_ratio, 1),
                "Error": r.error or "",
            }
            for r in results
        ]
    ).sort_values("WER de vuelta", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        "WER de vuelta": st.column_config.ProgressColumn(
            "WER de vuelta", format="%.1f%%", min_value=0.0, max_value=1.0
        ),
        "Inglés": st.column_config.ProgressColumn(
            "Inglés bien dicho", format="%.0f%%", min_value=0.0, max_value=1.0
        ),
    },
)

st.subheader("Escuchá y juzgá vos")
st.caption(
    "Ni la inteligibilidad ni el inglés dicen si suena natural, y la entonación de las "
    "preguntas no la mide ninguna métrica. Eso solo lo decide tu oído."
)
for r in valid:
    if not r.sample_path or not Path(r.sample_path).is_file():
        continue
    st.markdown(
        f"**{r.label}** — {r.wer:.1%} de WER, inglés {r.english_ok}/{r.english_total}, "
        f"{r.first_chunk_s:.2f}s al primer audio"
    )
    left, right = st.columns(2)
    with left:
        st.caption("Frase con extranjerismos")
        ruta = Path(r.sample_path)
        st.audio(ruta.read_bytes(), format=f"audio/{ruta.suffix[1:]}")
    with right:
        if r.question_sample_path and Path(r.question_sample_path).is_file():
            st.caption("Pregunta, para juzgar la entonación")
            ruta = Path(r.question_sample_path)
            st.audio(ruta.read_bytes(), format=f"audio/{ruta.suffix[1:]}")

if valid:
    st.subheader("Qué entendió el transcriptor")
    chosen = st.selectbox("Voz", [r.label for r in valid], key="detalle_voz")
    r = next(x for x in valid if x.label == chosen)
    st.dataframe(pd.DataFrame(r.samples), width="stretch", hide_index=True)
