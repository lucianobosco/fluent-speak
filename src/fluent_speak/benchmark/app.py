"""Benchmark del transcriptor, en el navegador.

Solo lee lo que dejó `fluent-speak bench`: aquí no se mide nada, para que abrir
la página no dispare cargas de modelos.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import voice_runner
from fluent_speak.benchmark.runner import ComboResult, load, pick_winner

RESULTADOS = Path("data/benchmark.json")
# Los históricos sí se versionan: data/ está fuera de git porque ahí vive el
# corpus, que pesa medio giga.
RESULTADOS_VOZ = Path("data/benchmark-voz.json")
HISTORICOS = Path("benchmarks")


def ultimo_disponible(reciente: Path, patron: str) -> Path | None:
    """El benchmark recién medido, o el más reciente de los guardados."""
    if reciente.is_file():
        return reciente
    guardados = sorted(HISTORICOS.glob(patron))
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


def pagina_transcriptor() -> None:
    origen = ultimo_disponible(RESULTADOS, "*-benchmark-*.json")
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


def tabla_voz(resultados: list[voice_runner.VoiceResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Motor": r.engine,
                "Voz": Path(r.voice).stem if "/" in r.voice else r.voice,
                "WER de vuelta": r.wer,
                "Primer audio (s)": round(r.first_chunk_s, 2),
                "Veces tiempo real": round(r.speed_ratio, 1),
                "Carga (s)": round(r.load_s, 1),
                "VRAM (MB)": r.vram_mb,
                "Error": r.error or "",
            }
            for r in resultados
        ]
    ).sort_values("WER de vuelta", na_position="last")


def pagina_voz() -> None:
    origen = ultimo_disponible(RESULTADOS_VOZ, "*-benchmark-voz-*.json")
    if origen is None:
        st.info("Todavía no hay resultados de voz. Ejecutá `make bench-voice`.")
        return

    st.caption(f"Fuente: `{origen}`")
    resultados = voice_runner.load(origen)
    validos = [r for r in resultados if not r.error]

    techo = st.sidebar.slider(
        "Techo de WER de vuelta",
        min_value=0.01,
        max_value=0.30,
        value=0.05,
        step=0.01,
        help="Si el transcriptor no entiende la voz, una persona tampoco.",
    )

    ganador, motivo = voice_runner.pick_winner(resultados, max_wer=techo)
    (st.success if ganador else st.warning)(motivo, icon="🏆" if ganador else "⚠️")

    st.subheader("Resultados")
    st.caption(
        "El WER de vuelta mide inteligibilidad: se sintetiza una frase conocida, "
        "se transcribe con la caja 2 y se compara con el original."
    )
    st.dataframe(
        tabla_voz(resultados),
        width="stretch",
        hide_index=True,
        column_config={
            "WER de vuelta": st.column_config.ProgressColumn(
                "WER de vuelta", format="%.1f%%", min_value=0.0, max_value=1.0
            )
        },
    )

    st.subheader("Escuchá y juzgá vos")
    st.caption("La inteligibilidad no dice si suena natural. Eso solo lo decide tu oído.")
    for r in validos:
        if not r.sample_path or not Path(r.sample_path).is_file():
            continue
        st.markdown(f"**{r.label}** — {r.wer:.1%} de WER, {r.first_chunk_s:.2f}s al primer audio")
        st.audio(Path(r.sample_path).read_bytes(), format=f"audio/{Path(r.sample_path).suffix[1:]}")

    if validos:
        st.subheader("Qué entendió el transcriptor")
        elegido = st.selectbox("Motor", [r.label for r in validos], key="voz_detalle")
        r = next(x for x in validos if x.label == elegido)
        st.dataframe(pd.DataFrame(r.samples), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Benchmarks", page_icon="📊", layout="wide")
    st.title("📊 Benchmarks")

    caja = st.sidebar.radio(
        "Qué mirar", ["Caja 2 · transcriptor", "Caja 3 · voz"], label_visibility="collapsed"
    )
    if caja.startswith("Caja 2"):
        pagina_transcriptor()
    else:
        pagina_voz()


main()
