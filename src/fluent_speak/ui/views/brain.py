"""Module 4: the one that reasons."""

import pandas as pd
import streamlit as st

from fluent_speak.benchmark import brain_runner
from fluent_speak.ui.common import (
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
st.title("Reasoning · from text to text")
st.caption(
    "Seventeen models, sixteen turns each. And they are not spoken to in clean text: every "
    "phrase is said out loud and transcribed back, with whatever errors that leaves behind. "
    "That is what they are really going to receive."
)

source = pick_measurement(RESULTS_BRAIN, "*-benchmark-brain-*.json")
if source is None:
    st.info("No brain results yet. Run `make bench-brain`.")
    st.stop()

results = load_results(
    source, lambda c: [brain_runner.BrainResult(**r) for r in c.get("results", [])]
)
if not results:
    st.info(
        f"`{source.name}` carries no results. A sweep that measured nothing leaves an "
        "empty file behind — and so does one saved by an older version of this project, "
        "which used different keys. Run the sweep again to write a fresh one."
    )
    st.stop()


valid = [r for r in results if not r.error]

wait_cap = remembered("cap_wait", 1.0)
discipline_floor = remembered("floor_discipline", 0.90)
wer_cap = remembered("cap_speakable", 0.05)

winner, reason = brain_runner.pick_winner(
    results, max_first_sentence_s=wait_cap, min_discipline=discipline_floor, max_wer=wer_cap
)
verdict(
    winner.label if winner else None,
    reason,
    installed_brain(),
    why="The only one that passed all three filters on all four passes of the sweep.",
)


def _controls() -> None:
    st.caption(
        "The three filters, in the order they drop candidates. Next to each one, how many "
        "survive: that is how you see which of the three is really deciding."
    )
    remaining = [r for r in valid if r.first_sentence_median_s <= wait_cap]
    st.slider("Ceiling to the first sentence (s)", 0.2, 12.0, step=0.1, key="cap_wait")
    st.caption(f"→ {len(remaining)} of {len(valid)} survive")

    remaining = [r for r in remaining if r.discipline >= discipline_floor]
    st.slider("Format discipline floor", 0.0, 1.0, step=0.05, key="floor_discipline")
    st.caption(f"→ {len(remaining)} survive")

    remaining = [r for r in remaining if r.speakable_wer <= wer_cap]
    st.slider("Speakability WER ceiling", 0.01, 0.30, step=0.01, key="cap_speakable")
    st.caption(f"→ {len(remaining)} survive")

    if st.button("↺ back to the rule's criterion", key="reset_brain"):
        st.session_state.update({"cap_wait": 1.0, "floor_discipline": 0.90, "cap_speakable": 0.05})
        st.rerun()


changed = (wait_cap, discipline_floor, wer_cap) != (1.0, 0.90, 0.05)
criterion(
    f"{wait_cap:.1f}s · {discipline_floor:.0%} discipline · {wer_cap:.0%} WER",
    changed,
    _controls,
)

column_help("""
**First sentence** — When the voice can start speaking. Not the first token: module 3 needs
a whole sentence to synthesise, so a model that dribbles out loose words for two seconds has
not yet said anything pronounceable. The median is used, so one slow turn does not colour the
number, with the worst case alongside.

**Format discipline** — Out of every hundred replies, how many can be read out loud as they
are. It fails on markdown, bullets, code blocks, emojis, drifting into English or going past
three sentences. Watch the decimals: it is a ratio over sixteen turns, so each badly shaped
reply is worth six points.

**Speakable WER** — The reply is taken, said by the voice and transcribed back. It catches
the model that answers with variable names, paths or URLs: the content can be perfect and
unpronounceable all the same.
""")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Model": r.model,
                "First sentence (s)": round(r.first_sentence_median_s, 2),
                "Worst case (s)": round(r.first_sentence_worst_s, 2),
                "Discipline": r.discipline * 100,
                "Speakable WER": r.speakable_wer * 100,
                "Tokens/s": round(r.tokens_per_s, 1),
                "VRAM (MB)": r.vram_mb,
                "Error": r.error or "",
            }
            for r in results
        ]
    ).sort_values("First sentence (s)", na_position="last"),
    width="stretch",
    hide_index=True,
    column_config={
        # Percentages, and Streamlit's printf format does not scale a fraction:
        # 0.875 with "%.0f%%" prints "1%". Scaled here instead, so the bar and
        # the number agree and the CSV download reads the same as the screen.
        "Discipline": st.column_config.ProgressColumn(
            "Discipline", format="%.0f%%", min_value=0.0, max_value=100.0
        ),
        "Speakable WER": st.column_config.ProgressColumn(
            "Speakable WER", format="%.1f%%", min_value=0.0, max_value=100.0
        ),
    },
)

if not valid:
    st.stop()

st.subheader("What each one answered")
st.caption("No metric tells you whether the answer is any use. Read them.")
chosen = st.selectbox("Model", [r.model for r in valid], key="detail_brain")
r = next(x for x in valid if x.model == chosen)

for number, sample in enumerate(r.samples, start=1):
    problem = sample.get("discipline", "")
    with st.expander(f"{number}. {sample['input'][:70]}", expanded=number == 1):
        st.markdown(f"**It was handed:** {sample['input']}")
        if problem:
            st.warning(f"Cannot be said as it is: {problem}")
        st.markdown(f"**It answered:** {sample['reply'] or '_nothing_'}")

        left, right = st.columns(2)
        left.metric("First sentence", f"{sample['first_sentence_s']:.2f}s")
        right.metric("WER when said", f"{sample['speakable_wer']:.1%}")
        if sample.get("understood_back"):
            st.caption(f"Said and transcribed back: {sample['understood_back']}")

        # On demand rather than on open: the body of an expander is rendered even
        # while collapsed, so synthesising here left the page blank for several
        # seconds just from picking a model.
        if st.button("🔊 Listen", key=f"listen-{r.model}-{number}"):
            from fluent_speak.ui.views._audio import speak

            with st.spinner("Synthesising…"):
                try:
                    audio, audio_format = speak(sample["reply"])
                except Exception as exc:  # noqa: BLE001 - it gets shown to the user
                    st.error(f"Could not synthesise: {exc}")
                else:
                    if audio:
                        st.audio(audio, format=f"audio/{audio_format}")
