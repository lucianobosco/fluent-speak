"""Benchmark del transcriptor, en el navegador.

Solo lee lo que dejó `fluent-speak bench`: aquí no se mide nada, para que abrir
la página no dispare cargas de modelos.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fluent_speak.benchmark.runner import ComboResult, load, pick_winner

RESULTADOS = Path("data/benchmark.json")
# Los históricos sí se versionan: data/ está fuera de git porque ahí vive el
# corpus, que pesa medio giga.
HISTORICOS = Path("benchmarks")


def ultimo_disponible() -> Path | None:
    """El benchmark recién medido, o el más reciente de los guardados."""
    if RESULTADOS.is_file():
        return RESULTADOS
    guardados = sorted(HISTORICOS.glob("*.json"))
    return guardados[-1] if guardados else None


def tabla(resultados: list[ComboResult]) -> pd.DataFrame:
    """Una fila por combinación, ordenada de menos a más error."""
    filas = [
        {
            "Modelo": r.model,
            "Dónde": r.device,
            "Precisión": r.compute_type,
            "WER": r.wer,
            "Veces tiempo real": round(r.speed_ratio, 1),
            "s por s de audio": round(r.s_per_audio_s, 3),
            "Carga (s)": round(r.load_s, 1),
            "VRAM (MB)": r.vram_mb,
            "Muestras": r.samples,
            "Error": r.error or "",
        }
        for r in resultados
    ]
    return pd.DataFrame(filas).sort_values("WER", na_position="last")


def main() -> None:
    st.set_page_config(page_title="Benchmark del transcriptor", page_icon="📊", layout="wide")
    st.title("📊 Benchmark del transcriptor")

    origen = ultimo_disponible()
    if origen is None:
        st.info("Todavía no hay resultados. Ejecutá `make bench`.")
        return

    st.caption(f"Fuente: `{origen}`")
    resultados = load(origen)
    validos = [r for r in resultados if not r.error]

    techo = st.sidebar.slider(
        "Techo de error (WER)",
        min_value=0.02,
        max_value=0.40,
        value=0.10,
        step=0.01,
        help="Por encima de esto una combinación se descarta, por rápida que sea.",
    )

    ganador, motivo = pick_winner(resultados, max_wer=techo)
    (st.success if ganador else st.warning)(motivo, icon="🏆" if ganador else "⚠️")

    if validos:
        izquierda, derecha = st.columns(2)
        mas_fiel = min(validos, key=lambda r: r.wer)
        mas_rapido = min(validos, key=lambda r: r.s_per_audio_s)
        izquierda.metric("Más fiel", mas_fiel.model, f"{mas_fiel.wer:.1%} WER")
        derecha.metric("Más rápido", mas_rapido.model, f"{mas_rapido.speed_ratio:.1f}x tiempo real")

    st.subheader("Resultados")
    st.dataframe(
        tabla(resultados),
        width="stretch",
        hide_index=True,
        column_config={
            "WER": st.column_config.ProgressColumn(
                "WER", format="%.1f%%", min_value=0.0, max_value=1.0
            )
        },
    )

    if validos:
        st.subheader("Error contra velocidad")
        st.caption("Abajo a la izquierda es lo bueno: poco error y poco tiempo.")
        dispersión = pd.DataFrame(
            {
                "s por s de audio": [r.s_per_audio_s for r in validos],
                "WER": [r.wer for r in validos],
                "combinación": [r.label for r in validos],
            }
        )
        st.scatter_chart(dispersión, x="s por s de audio", y="WER", color="combinación")

    st.subheader("Qué transcribió cada uno")
    elegido = st.selectbox("Combinación", [r.label for r in validos]) if validos else None
    if elegido:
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


main()
