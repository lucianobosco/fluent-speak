"""The transcription module: from audio to text."""

import pandas as pd
import streamlit as st

from fluent_speak.benchmark.runner import ComboResult, pick_winner
from fluent_speak.ui.comun import (
    RESULTS_TRANSCRIBER,
    column_help,
    criterion,
    installed_transcriber,
    load_results,
    page_style,
    pick_measurement,
    remembered,
    verdict,
)

page_style()
st.title("Transcripción · de audio a texto")
st.caption(
    "Doce combinaciones de modelo, dispositivo y precisión, medidas contra frases de "
    "rioplatense grabadas por personas, con su texto exacto al lado."
)

source = pick_measurement(RESULTS_TRANSCRIBER, "*-benchmark-nvidia*.json")
if source is None:
    st.info("Todavía no hay resultados. Ejecutá `make bench`.")
    st.stop()

results = load_results(source, lambda c: [ComboResult(**r) for r in c.get("resultados", [])])
valid = [r for r in results if not r.error]

cap = remembered("techo_transcriptor", 0.10)
winner, reason = pick_winner(results, max_wer=cap)

verdict(
    winner.label if winner else None,
    reason,
    installed_transcriber(),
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


criterion(f"descartar por encima del {cap:.0%} de error", cap != 0.10, _controles)

column_help("""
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
            for r in results
        ]
    ).sort_values("WER", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        "WER": st.column_config.ProgressColumn("WER", format="%.1f%%", min_value=0.0, max_value=1.0)
    },
)

if valid:
    st.subheader("Error contra velocidad")
    st.caption("Abajo a la izquierda es lo bueno: poco error y poco tiempo.")
    st.scatter_chart(
        pd.DataFrame(
            {
                "s por s de audio": [r.s_per_audio_s for r in valid],
                "WER": [r.wer for r in valid],
                "combinación": [r.label for r in valid],
            }
        ),
        x="s por s de audio",
        y="WER",
        color="combinación",
    )

    st.subheader("Qué transcribió cada uno")
    chosen = st.selectbox("Combinación", [r.label for r in valid], key="detalle_transcriptor")
    result = next(r for r in valid if r.label == chosen)
    st.dataframe(
        pd.DataFrame(result.transcriptions),
        width="stretch",
        hide_index=True,
        column_config={
            "wer": st.column_config.ProgressColumn(
                "WER", format="%.0f%%", min_value=0.0, max_value=1.0
            )
        },
    )
