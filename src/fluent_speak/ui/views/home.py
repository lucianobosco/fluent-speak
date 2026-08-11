"""What this is, and what ended up installed in each module.

This is the screen that was missing: the interface used to show numbers without
ever saying what is installed or why the pipeline starts at the second stage.
"""

import streamlit as st

from fluent_speak.ui.common import installed_brain, installed_transcriber, installed_voice

st.markdown(
    """
    <style>
      [data-testid="stMainBlockContainer"] h1 { font-size: 1.9rem; margin-bottom: .2rem; }

      /* Same panel language as the simulator: a titled card, lifted off the page
         by a hairline, so the app looks like one thing and not four pages that
         happen to share a sidebar. */
      [class*="st-key-card-"] {
        background: #181b22; border: 1px solid #ffffff1f; border-radius: .6rem;
        padding: 1rem 1.1rem .9rem; height: 100%;
      }
      [class*="st-key-card-"] h5 {
        border-bottom: 1px solid #ffffff1f; padding-bottom: .5rem; margin: 0 0 .7rem;
        font-size: .95rem;
      }
      [class*="st-key-card-"] h5 a { display: none; }
      /* The module that does not exist yet is drawn as an outline */
      .st-key-card-capture { border-style: dashed; opacity: .6; }

      .fs-chosen { font-size: 1.05rem; font-weight: 600; line-height: 1.3; }
      .fs-figure { font-size: .8rem; opacity: .6; margin-top: .15rem; }
      .fs-flow {
        font-size: .8rem; opacity: .5; letter-spacing: .02em; margin: .3rem 0 1.4rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Four modules, and what ended up installed in each")
st.caption(
    "No module knows the others exist. Each one was chosen by measuring, not by eye: "
    "open any of them to see what it was compared against and why the winner won."
)
st.markdown(
    '<div class="fs-flow">CAPTURE → TRANSCRIPTION → REASONING → SPEECH SYNTHESIS</div>',
    unsafe_allow_html=True,
)

# In the order the audio actually travels, which is not the order they were built
MODULES = [
    {
        "key": "capture",
        "title": "Capture",
        "does": "Opens the microphone, cuts when you stop talking and drops anything that "
        "is not your voice.",
        "chosen": "Not built",
        "figure": "the only one that touches hardware",
        "target": None,
    },
    {
        "key": "stt",
        "title": "Transcription · STT",
        "does": "Audio to text. No state and no hardware, so it can be tested from files.",
        "chosen": installed_transcriber().label,
        "figure": "2.0% error on real speech",
        "target": "transcriber",
    },
    {
        "key": "llm",
        "title": "Reasoning · LLM",
        "does": "Text to text, with a memory of the conversation of its own.",
        "chosen": installed_brain().label,
        "figure": "0.75s to the first sentence",
        "target": "brain",
    },
    {
        "key": "tts",
        "title": "Speech synthesis · TTS",
        "does": "Text to audio. Measured by how much survives being transcribed back.",
        "chosen": installed_voice().label,
        "figure": "1.4% round-trip WER",
        "target": "voice",
    },
]

for row in (MODULES[:2], MODULES[2:]):
    for col, mod in zip(st.columns(2, gap="medium"), row, strict=True):
        with col, st.container(key=f"card-{mod['key']}"):
            st.markdown(f"##### {mod['title']}")
            st.caption(mod["does"])
            st.markdown(
                f'<div class="fs-chosen">{mod["chosen"]}</div>'
                f'<div class="fs-figure">{mod["figure"]}</div>',
                unsafe_allow_html=True,
            )
            if mod["target"]:
                st.page_link(
                    f"views/{mod['target']}.py",
                    label="How it was chosen",
                    icon=":material/arrow_forward:",
                )

st.info(
    "In two of the three measured modules, what is installed is **not** what the decision "
    "rule would pick. That is not an oversight: each page shows both and explains why the "
    "rule was disobeyed. The long version is in `RESULTS.md`.",
    icon="📌",
)
