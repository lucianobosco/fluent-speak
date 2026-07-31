"""Caja 3: de texto a audio."""

from pathlib import Path

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import voice_runner
from fluent_speak.ui.comun import (
    RESULTADOS_VOZ,
    ayuda,
    criterio,
    elegir_medicion,
    leer,
    puesto_voz,
    recordado,
    veredicto,
)

st.title("La voz · de texto a audio")
st.caption(
    "Trece voces: todas las publicadas en es-AR, es-UY y es-ES por los dos motores que "
    "las tienen. Nada clonado."
)

origen = elegir_medicion(RESULTADOS_VOZ, "*-benchmark-voz-*.json")
if origen is None:
    st.info("Todavía no hay resultados de voz. Ejecutá `make bench-voice`.")
    st.stop()

resultados = leer(
    origen, lambda c: [voice_runner.VoiceResult(**r) for r in c.get("resultados", [])]
)
validos = [r for r in resultados if not r.error]

techo = recordado("techo_voz", 0.05)
ganador, motivo = voice_runner.pick_winner(resultados, max_wer=techo)

veredicto(
    ganador.label if ganador else None,
    motivo,
    puesto_voz(),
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


criterio(f"descartar por encima del {techo:.0%} de WER de vuelta", techo != 0.05, _controles)

st.error(
    "**Ojo: este número mide la tubería, no la voz.** Al transcriptor se le pasa de "
    "antemano una lista con el vocabulario del dominio, y esa chuleta le rescata palabras "
    "que la voz pronuncia mal. A Tomás no le cambia nada, porque no la necesita; a Elena "
    "la sube del 10,0% al 2,5%. Tu oído no lleva chuleta: si la voz dice *Baki TV Keri*, "
    "vos oís eso por mucho que Whisper lo recupere.",
    icon="⚠️",
)

ayuda("""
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
            for r in resultados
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
for r in validos:
    if not r.sample_path or not Path(r.sample_path).is_file():
        continue
    st.markdown(
        f"**{r.label}** — {r.wer:.1%} de WER, inglés {r.english_ok}/{r.english_total}, "
        f"{r.first_chunk_s:.2f}s al primer audio"
    )
    izquierda, derecha = st.columns(2)
    with izquierda:
        st.caption("Frase con extranjerismos")
        ruta = Path(r.sample_path)
        st.audio(ruta.read_bytes(), format=f"audio/{ruta.suffix[1:]}")
    with derecha:
        if r.question_sample_path and Path(r.question_sample_path).is_file():
            st.caption("Pregunta, para juzgar la entonación")
            ruta = Path(r.question_sample_path)
            st.audio(ruta.read_bytes(), format=f"audio/{ruta.suffix[1:]}")

if validos:
    st.subheader("Qué entendió el transcriptor")
    elegido = st.selectbox("Voz", [r.label for r in validos], key="detalle_voz")
    r = next(x for x in validos if x.label == elegido)
    st.dataframe(pd.DataFrame(r.samples), width="stretch", hide_index=True)
