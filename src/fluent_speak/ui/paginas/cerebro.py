"""Caja 4: el que razona."""

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import brain_runner
from fluent_speak.ui.comun import (
    RESULTADOS_CEREBRO,
    ayuda,
    criterio,
    elegir_medicion,
    leer,
    puesto_cerebro,
    recordado,
    veredicto,
)

st.title("El cerebro · el que razona")
st.caption(
    "Diecisiete modelos, dieciséis turnos cada uno. Y no se les habla en texto limpio: "
    "se les dice cada frase con la voz y se transcribe de vuelta, con los errores que "
    "eso deja. Es lo que van a recibir."
)

origen = elegir_medicion(RESULTADOS_CEREBRO, "*-benchmark-cerebro-*.json")
if origen is None:
    st.info("Todavía no hay resultados del cerebro. Ejecutá `make bench-brain`.")
    st.stop()

resultados = leer(
    origen, lambda c: [brain_runner.BrainResult(**r) for r in c.get("resultados", [])]
)
validos = [r for r in resultados if not r.error]

espera = recordado("techo_espera", 1.0)
disciplina = recordado("suelo_disciplina", 0.90)
techo_wer = recordado("techo_decible", 0.05)

ganador, motivo = brain_runner.pick_winner(
    resultados, max_first_sentence_s=espera, min_discipline=disciplina, max_wer=techo_wer
)
veredicto(
    ganador.label if ganador else None,
    motivo,
    puesto_cerebro(),
    porque="Es el único que pasó los tres filtros en las cuatro pasadas del barrido.",
)


def _controles() -> None:
    st.caption(
        "Los tres filtros, en el orden en que descartan. Al lado de cada uno, cuántos "
        "candidatos sobreviven: así se ve cuál de los tres es el que de verdad decide."
    )
    quedan = [r for r in validos if r.first_sentence_median_s <= espera]
    st.slider("Techo hasta la primera frase (s)", 0.2, 12.0, step=0.1, key="techo_espera")
    st.caption(f"→ sobreviven {len(quedan)} de {len(validos)}")

    quedan = [r for r in quedan if r.discipline >= disciplina]
    st.slider("Suelo de disciplina de formato", 0.0, 1.0, step=0.05, key="suelo_disciplina")
    st.caption(f"→ sobreviven {len(quedan)}")

    quedan = [r for r in quedan if r.speakable_wer <= techo_wer]
    st.slider("Techo de WER de decibilidad", 0.01, 0.30, step=0.01, key="techo_decible")
    st.caption(f"→ sobreviven {len(quedan)}")

    if st.button("↺ volver al criterio de la regla", key="reset_cerebro"):
        st.session_state.update(
            {"techo_espera": 1.0, "suelo_disciplina": 0.90, "techo_decible": 0.05}
        )
        st.rerun()


cambiado = (espera, disciplina, techo_wer) != (1.0, 0.90, 0.05)
criterio(
    f"{espera:.1f}s · {disciplina:.0%} de disciplina · {techo_wer:.0%} de WER", cambiado, _controles
)

ayuda("""
**Primera frase** — Cuándo puede empezar a hablar la voz. No es el primer token: la caja
3 necesita una frase entera para sintetizar, así que un modelo que suelta palabras
sueltas durante dos segundos todavía no dijo nada pronunciable. Va la mediana, para que
un turno lento aislado no tiña el número, y el peor caso al lado.

**Disciplina de formato** — De cada cien respuestas, cuántas se pueden leer en voz alta
tal cual. Se cae por markdown, viñetas, bloques de código, emojis, irse al inglés o
pasarse de tres frases. Ojo con las décimas: es una proporción sobre dieciséis turnos,
así que cada respuesta mal formada vale seis puntos.

**WER decible** — Se agarra la respuesta, se la hace decir por la voz y se la transcribe
de vuelta. Caza al modelo que contesta con nombres de variable, rutas o URLs: el
contenido puede estar perfecto y ser impronunciable igual.
""")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Modelo": r.model,
                "Primera frase (s)": round(r.first_sentence_median_s, 2),
                "Peor caso (s)": round(r.first_sentence_worst_s, 2),
                "Disciplina": r.discipline,
                "WER decible": r.speakable_wer,
                "Tokens/s": round(r.tokens_per_s, 1),
                "VRAM (MB)": r.vram_mb,
                "Error": r.error or "",
            }
            for r in resultados
        ]
    ).sort_values("Primera frase (s)", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        "Disciplina": st.column_config.ProgressColumn(
            "Disciplina", format="%.0f%%", min_value=0.0, max_value=1.0
        ),
        "WER decible": st.column_config.ProgressColumn(
            "WER decible", format="%.1f%%", min_value=0.0, max_value=1.0
        ),
    },
)

if not validos:
    st.stop()

st.subheader("Qué contestó cada uno")
st.caption("Ninguna métrica dice si la respuesta sirve. Leelas.")
elegido = st.selectbox("Modelo", [r.model for r in validos], key="detalle_cerebro")
r = next(x for x in validos if x.model == elegido)

for numero, muestra in enumerate(r.samples, start=1):
    problema = muestra.get("disciplina", "")
    with st.expander(f"{numero}. {muestra['entrada'][:70]}", expanded=numero == 1):
        st.markdown(f"**Le llegó:** {muestra['entrada']}")
        if problema:
            st.warning(f"No se puede decir tal cual: {problema}")
        st.markdown(f"**Contestó:** {muestra['respuesta'] or '_nada_'}")

        izquierda, derecha = st.columns(2)
        izquierda.metric("Primera frase", f"{muestra['primera_frase_s']:.2f}s")
        derecha.metric("WER al decirla", f"{muestra['wer_decible']:.1%}")
        if muestra.get("entendido_de_vuelta"):
            st.caption(f"Dicha y transcrita de vuelta: {muestra['entendido_de_vuelta']}")

        # Bajo demanda y no al abrir: el cuerpo de un expander se renderiza
        # aunque esté plegado, así que sintetizar acá dejaba la página en blanco
        # varios segundos nada más elegir un modelo.
        if st.button("🔊 Escuchar", key=f"oir-{r.model}-{numero}"):
            from fluent_speak.ui.paginas._audio import decir

            with st.spinner("Sintetizando…"):
                try:
                    audio, formato = decir(muestra["respuesta"])
                except Exception as exc:  # noqa: BLE001 - se lo muestro al usuario
                    st.error(f"No se pudo sintetizar: {exc}")
                else:
                    if audio:
                        st.audio(audio, format=f"audio/{formato}")
