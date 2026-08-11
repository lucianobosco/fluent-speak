"""Module 3: from text to audio."""

from pathlib import Path

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import voice_runner
from fluent_speak.ui.common import (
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
st.title("Speech synthesis · from text to audio")
st.caption(
    "Thirteen voices: every one published in es-AR, es-UY and es-ES by the two engines "
    "that have them. Nothing cloned."
)

source = pick_measurement(RESULTS_VOICE, "*-benchmark-voice-*.json")
if source is None:
    st.info("No voice results yet. Run `make bench-voice`.")
    st.stop()

results = load_results(
    source, lambda c: [voice_runner.VoiceResult(**r) for r in c.get("results", [])]
)
if not results:
    st.info(
        f"`{source.name}` carries no results. A sweep that measured nothing leaves an "
        "empty file behind — and so does one saved by an older version of this project, "
        "which used different keys. Run the sweep again to write a fresh one."
    )
    st.stop()


valid = [r for r in results if not r.error]

cap = remembered("cap_voice", 0.05)
winner, reason = voice_runner.pick_winner(results, max_wer=cap)

verdict(
    winner.label if winner else None,
    reason,
    installed_voice(),
    why=(
        "Tomás is the only one that comes first in both measurements, with and without the "
        "cheat sheet. The voice the rule picks only gets under the ceiling **because** of "
        "the transcriber's cheat sheet, and it is Castilian on top of that. See the warning "
        "below."
    ),
)


def _controls() -> None:
    st.slider(
        "Round-trip WER ceiling",
        0.01,
        0.30,
        step=0.01,
        key="cap_voice",
        help="If the transcriber cannot understand the voice, a person will not either.",
    )
    if st.button("↺ back to the rule's criterion (5%)", key="reset_voice"):
        st.session_state["cap_voice"] = 0.05
        st.rerun()


criterion(f"drop anything above {cap:.0%} round-trip WER", cap != 0.05, _controls)

st.error(
    "**Careful: this number measures the pipeline, not the voice.** The transcriber is "
    "handed a list of the domain vocabulary in advance, and that cheat sheet rescues words "
    "the voice mispronounces. It changes nothing for Tomás, which does not need it; it "
    "moves Elena from 10.0% to 2.5%. Your ear carries no cheat sheet: if the voice says "
    "*Baki TV Keri*, that is what you hear, however well Whisper recovers it.",
    icon="⚠️",
)

column_help("""
**Round-trip WER** — It is made to say a phrase we already know, that audio is transcribed
with module 2 and compared against the original. If the machine cannot understand it, you
will not either. What it does **not** tell you is whether it sounds natural or whether it
lifts the intonation on a question: a voice can read a question dead flat and still score
0%.

**English said right** — How many of the twelve English terms —*bucket*, *deploy*,
*pull request*, *tests*…— survive the trip. This is the column that decides: talking about
code, these are the words you are going to use.

**First audio** — When sound starts. Among the edge voices this is network time rather than
a property of the voice: all seven sit between 0.29 and 0.31 s.
""")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Engine": r.engine,
                "Voice": Path(r.voice).stem if "/" in r.voice else r.voice,
                "Round-trip WER": r.wer * 100,
                "English": r.english_ratio * 100,
                "Loses": ", ".join(sorted(set(r.english_lost))),
                "First audio (s)": round(r.first_chunk_s, 2),
                "Realtime factor": round(r.speed_ratio, 1),
                "Error": r.error or "",
            }
            for r in results
        ]
    ).sort_values("Round-trip WER", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        # Percentages, and Streamlit's printf format does not scale a fraction:
        # 0.875 with "%.0f%%" prints "1%". Scaled here instead, so the bar and
        # the number agree and the CSV download reads the same as the screen.
        "Round-trip WER": st.column_config.ProgressColumn(
            "Round-trip WER", format="%.1f%%", min_value=0.0, max_value=100.0
        ),
        "English": st.column_config.ProgressColumn(
            "English said right", format="%.0f%%", min_value=0.0, max_value=100.0
        ),
    },
)

st.subheader("Listen and judge for yourself")
st.caption(
    "Neither intelligibility nor the English words tell you whether it sounds natural, and "
    "no metric here measures the intonation of a question. Only your ear decides that."
)
for r in valid:
    if not r.sample_path or not Path(r.sample_path).is_file():
        continue
    st.markdown(
        f"**{r.label}** — {r.wer:.1%} WER, English {r.english_ok}/{r.english_total}, "
        f"{r.first_chunk_s:.2f}s to the first audio"
    )
    left, right = st.columns(2)
    with left:
        st.caption("A phrase full of loanwords")
        path = Path(r.sample_path)
        st.audio(path.read_bytes(), format=f"audio/{path.suffix[1:]}")
    with right:
        if r.question_sample_path and Path(r.question_sample_path).is_file():
            st.caption("A question, to judge the intonation")
            path = Path(r.question_sample_path)
            st.audio(path.read_bytes(), format=f"audio/{path.suffix[1:]}")

if valid:
    st.subheader("What the transcriber understood")
    chosen = st.selectbox("Voice", [r.label for r in valid], key="detail_voice")
    r = next(x for x in valid if x.label == chosen)
    st.dataframe(pd.DataFrame(r.samples), width="stretch", hide_index=True)
