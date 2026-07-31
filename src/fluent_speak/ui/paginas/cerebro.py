"""Module 4: the one that reasons."""

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import brain_runner
from fluent_speak.ui.comun import (
    RESULTS_BRAIN,
    column_help,
    criterion,
    installed_brain,
    load_results,
    page_style,
    pick_measurement,
    remembered,
    verdict,
)

page_style()
st.title("Razonamiento · de texto a texto")
st.caption(
    "Diecisiete modelos, dieciséis turnos cada uno. Y no se les habla en texto limpio: "
    "se les dice cada frase con la voz y se transcribe de vuelta, con los errores que "
    "eso deja. Es lo que van a recibir."
)

source = pick_measurement(RESULTS_BRAIN, "*-benchmark-cerebro-*.json")
if source is None:
    st.info("Todavía no hay resultados del cerebro. Ejecutá `make bench-brain`.")
    st.stop()

results = load_results(
    source, lambda c: [brain_runner.BrainResult(**r) for r in c.get("resultados", [])]
)
valid = [r for r in results if not r.error]

wait_cap = remembered("techo_espera", 1.0)
discipline_floor = remembered("suelo_disciplina", 0.90)
wer_cap = remembered("techo_decible", 0.05)

winner, reason = brain_runner.pick_winner(
    results, max_first_sentence_s=wait_cap, min_discipline=discipline_floor, max_wer=wer_cap
)
verdict(
    winner.label if winner else None,
    reason,
    installed_brain(),
    porque="Es el único que pasó los tres filtros en las cuatro pasadas del barrido.",
)


def _controles() -> None:
    st.caption(
        "Los tres filtros, en el orden en que descartan. Al lado de cada uno, cuántos "
        "candidatos sobreviven: así se ve cuál de los tres es el que de verdad decide."
    )
    remaining = [r for r in valid if r.first_sentence_median_s <= wait_cap]
    st.slider("Techo hasta la primera frase (s)", 0.2, 12.0, step=0.1, key="techo_espera")
    st.caption(f"→ sobreviven {len(remaining)} de {len(valid)}")

    remaining = [r for r in remaining if r.discipline >= discipline_floor]
    st.slider("Suelo de disciplina de formato", 0.0, 1.0, step=0.05, key="suelo_disciplina")
    st.caption(f"→ sobreviven {len(remaining)}")

    remaining = [r for r in remaining if r.speakable_wer <= wer_cap]
    st.slider("Techo de WER de decibilidad", 0.01, 0.30, step=0.01, key="techo_decible")
    st.caption(f"→ sobreviven {len(remaining)}")

    if st.button("↺ volver al criterio de la regla", key="reset_cerebro"):
        st.session_state.update(
            {"techo_espera": 1.0, "suelo_disciplina": 0.90, "techo_decible": 0.05}
        )
        st.rerun()


changed = (wait_cap, discipline_floor, wer_cap) != (1.0, 0.90, 0.05)
criterion(
    f"{wait_cap:.1f}s · {discipline_floor:.0%} de disciplina · {wer_cap:.0%} de WER",
    changed,
    _controles,
)

column_help("""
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
            for r in results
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

if not valid:
    st.stop()

st.subheader("Qué contestó cada uno")
st.caption("Ninguna métrica dice si la respuesta sirve. Leelas.")
chosen = st.selectbox("Modelo", [r.model for r in valid], key="detalle_cerebro")
r = next(x for x in valid if x.model == chosen)

for number, sample in enumerate(r.samples, start=1):
    problem = sample.get("disciplina", "")
    with st.expander(f"{number}. {sample['entrada'][:70]}", expanded=number == 1):
        st.markdown(f"**Le llegó:** {sample['entrada']}")
        if problem:
            st.warning(f"No se puede decir tal cual: {problem}")
        st.markdown(f"**Contestó:** {sample['respuesta'] or '_nada_'}")

        left, right = st.columns(2)
        left.metric("Primera frase", f"{sample['primera_frase_s']:.2f}s")
        right.metric("WER al decirla", f"{sample['wer_decible']:.1%}")
        if sample.get("entendido_de_vuelta"):
            st.caption(f"Dicha y transcrita de vuelta: {sample['entendido_de_vuelta']}")

        # On demand rather than on open: the body of an expander is rendered even
        # while collapsed, so synthesising here left the page blank for several
        # seconds just from picking a model.
        if st.button("🔊 Escuchar", key=f"oir-{r.model}-{number}"):
            from fluent_speak.ui.paginas._audio import speak

            with st.spinner("Sintetizando…"):
                try:
                    audio, audio_format = speak(sample["respuesta"])
                except Exception as exc:  # noqa: BLE001 - it gets shown to the user
                    st.error(f"No se pudo sintetizar: {exc}")
                else:
                    if audio:
                        st.audio(audio, format=f"audio/{audio_format}")
