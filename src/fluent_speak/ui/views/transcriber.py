"""The transcription module: from audio to text."""

import pandas as pd
import streamlit as st

from fluent_speak.benchmark.runner import ComboResult, pick_winner
from fluent_speak.ui.common import (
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
st.title("Transcription · from audio to text")
st.caption(
    "Twelve combinations of model, device and precision, measured against Rioplatense "
    "Spanish phrases recorded by people, with their exact text alongside."
)

source = pick_measurement(RESULTS_TRANSCRIBER, "*-benchmark-nvidia*.json")
if source is None:
    st.info("No results yet. Run `make bench`.")
    st.stop()

results = load_results(source, lambda c: [ComboResult(**r) for r in c.get("results", [])])
if not results:
    st.info(
        f"`{source.name}` carries no results. A sweep that measured nothing leaves an "
        "empty file behind — and so does one saved by an older version of this project, "
        "which used different keys. Run the sweep again to write a fresh one."
    )
    st.stop()


valid = [r for r in results if not r.error]

cap = remembered("cap_transcriber", 0.10)
winner, reason = pick_winner(results, max_wer=cap)

verdict(
    winner.label if winner else None,
    reason,
    installed_transcriber(),
    why=(
        "The rule looks only at speed among those that pass, and `turbo` on GPU gets it "
        "right almost three times as often for six hundredths of a second. It was "
        "disobeyed on purpose."
    ),
)


def _controls() -> None:
    st.slider(
        "Error ceiling (WER)",
        0.02,
        0.40,
        step=0.01,
        key="cap_transcriber",
        help="Above this a combination is dropped, however fast it is.",
    )
    if st.button("↺ back to the rule's criterion (10%)", key="reset_transcriber"):
        st.session_state["cap_transcriber"] = 0.10
        st.rerun()


criterion(f"drop anything above {cap:.0%} error", cap != 0.10, _controls)

column_help("""
**WER** — Out of every hundred words, how many came out wrong: changed, invented or
swallowed. 2% is one in fifty; 20% is one in five and nothing can be followed any more.
It is compared against what the person actually said, lowercased and with accents and
punctuation removed.

**Realtime factor** — How many seconds of audio it gets through per second of clock time.
19x means a minute of talking is transcribed in three seconds. Below 1x it is no use for
a conversation.

**Load** — How long it takes to be ready. Paid once per process, not per phrase.
""")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Model": r.model,
                "Where": r.device,
                "Precision": r.compute_type,
                "WER": r.wer * 100,
                "Realtime factor": round(r.speed_ratio, 1),
                "Load (s)": round(r.load_s, 1),
                "VRAM (MB)": r.vram_mb,
                "Error": r.error or "",
            }
            for r in results
        ]
    ).sort_values("WER", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        # Percentages, and Streamlit's printf format does not scale a fraction:
        # 0.875 with "%.0f%%" prints "1%". Scaled here instead, so the bar and
        # the number agree and the CSV download reads the same as the screen.
        "WER": st.column_config.ProgressColumn(
            "WER", format="%.1f%%", min_value=0.0, max_value=100.0
        )
    },
)

if valid:
    st.subheader("Error against speed")
    st.caption("Bottom left is the good corner: little error, little time.")
    st.scatter_chart(
        pd.DataFrame(
            {
                "s per s of audio": [r.s_per_audio_s for r in valid],
                "WER": [r.wer for r in valid],
                "combination": [r.label for r in valid],
            }
        ),
        x="s per s of audio",
        y="WER",
        color="combination",
    )

    st.subheader("What each one transcribed")
    chosen = st.selectbox("Combination", [r.label for r in valid], key="detail_transcriber")
    result = next(r for r in valid if r.label == chosen)
    st.dataframe(
        pd.DataFrame(result.transcriptions).assign(wer=lambda d: d["wer"] * 100),
        width="stretch",
        hide_index=True,
        column_config={
            "wer": st.column_config.ProgressColumn(
                "WER", format="%.0f%%", min_value=0.0, max_value=100.0
            )
        },
    )
