"""Caja 2: de audio a texto."""

import pandas as pd
import streamlit as st

from fluent_speak.benchmark.runner import ComboResult, pick_winner
from fluent_speak.ui.comun import (
    RESULTADOS_TRANSCRIPTOR,
    ayuda,
    criterio,
    elegir_medicion,
    leer,
    puesto_transcriptor,
    recordado,
    veredicto,
)

st.title("El transcriptor · de audio a texto")
st.caption(
    "Doce combinaciones de modelo, dispositivo y precisión, medidas contra frases de "
    "rioplatense grabadas por personas, con su texto exacto al lado."
)

origen = elegir_medicion(RESULTADOS_TRANSCRIPTOR, "*-benchmark-nvidia*.json")
if origen is None:
    st.info("Todavía no hay resultados. Ejecutá `make bench`.")
    st.stop()

resultados = leer(origen, lambda c: [ComboResult(**r) for r in c.get("resultados", [])])
validos = [r for r in resultados if not r.error]

techo = recordado("techo_transcriptor", 0.10)
ganador, motivo = pick_winner(resultados, max_wer=techo)

veredicto(
    ganador.label if ganador else None,
    motivo,
    puesto_transcriptor(),
    porque=(
        "La regla mira solo la velocidad entre los que aprueban, y `turbo` en GPU acierta "
        "casi tres veces más con seis centésimas de diferencia. Se le desobedeció a "
        "propósito."
    ),
)


def _controles() -> None:
    st.slider(
        "Techo de error (WER)",
        0.02,
        0.40,
        step=0.01,
        key="techo_transcriptor",
        help="Por encima de esto una combinación se descarta, por rápida que sea.",
    )
    if st.button("↺ volver al criterio de la regla (10%)", key="reset_transcriptor"):
        st.session_state["techo_transcriptor"] = 0.10
        st.rerun()


criterio(f"descartar por encima del {techo:.0%} de error", techo != 0.10, _controles)

ayuda("""
**WER** — De cada cien palabras, cuántas salieron mal: cambiadas, inventadas o comidas.
2% es una cada cincuenta; 20% es una de cada cinco y ya no se entiende nada. Se compara
contra lo que la persona dijo de verdad, pasando todo a minúsculas y sin tildes ni
puntuación.

**Veces tiempo real** — Cuántos segundos de audio despacha por cada segundo de reloj.
19x quiere decir que un minuto de charla se transcribe en tres segundos. Por debajo de
1x no sirve para conversar.

**Carga** — Lo que tarda en estar listo. Se paga una vez por proceso, no en cada frase.
""")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Modelo": r.model,
                "Dónde": r.device,
                "Precisión": r.compute_type,
                "WER": r.wer,
                "Veces tiempo real": round(r.speed_ratio, 1),
                "Carga (s)": round(r.load_s, 1),
                "VRAM (MB)": r.vram_mb,
                "Error": r.error or "",
            }
            for r in resultados
        ]
    ).sort_values("WER", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        "WER": st.column_config.ProgressColumn("WER", format="%.1f%%", min_value=0.0, max_value=1.0)
    },
)

if validos:
    st.subheader("Error contra velocidad")
    st.caption("Abajo a la izquierda es lo bueno: poco error y poco tiempo.")
    st.scatter_chart(
        pd.DataFrame(
            {
                "s por s de audio": [r.s_per_audio_s for r in validos],
                "WER": [r.wer for r in validos],
                "combinación": [r.label for r in validos],
            }
        ),
        x="s por s de audio",
        y="WER",
        color="combinación",
    )

    st.subheader("Qué transcribió cada uno")
    elegido = st.selectbox("Combinación", [r.label for r in validos], key="detalle_transcriptor")
    resultado = next(r for r in validos if r.label == elegido)
    st.dataframe(
        pd.DataFrame(resultado.transcriptions),
        width="stretch",
        hide_index=True,
        column_config={
            "wer": st.column_config.ProgressColumn(
                "WER", format="%.0f%%", min_value=0.0, max_value=1.0
            )
        },
    )
