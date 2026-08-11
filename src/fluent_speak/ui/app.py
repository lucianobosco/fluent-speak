"""Entry point of the interface.

Two sections, because they are two different kinds of thing: **Modules** is an
archive — it already happened, it lives in versioned JSON, you look it up — and
**Application** is the thing actually running.

Each page is its own script, so the heavy imports of one are not paid by the
other: dropping in to look at a table does not drag in the simulator or its
models.
"""

import streamlit as st

st.set_page_config(page_title="fluent-speak", page_icon="🎙️", layout="wide")

# The directory is `views/` and not `pages/` on purpose: a `pages/` directory next
# to the entry script is a magic name in Streamlit, and having it compete with the
# explicit `st.navigation` below is a confusion nobody needs.
APPLICATION = [
    st.Page("views/simulator.py", title="Simulator", icon=":material/forum:", url_path="simulator"),
]

# Named for what each one does, with the acronym anyone technical would search
# for. They used to be "box 2", "box 3", "box 4": the numbers are internal
# shorthand from the plan and say nothing to whoever opens the app.
MODULES = [
    # No `url_path`: the default page is served at the root and Streamlit ignores
    # it, so `/cajas` was a route that never existed — it answered with the shell
    # and then a "page not found" toast.
    st.Page("views/home.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(
        "views/transcriber.py",
        title="Transcription · STT",
        icon=":material/graphic_eq:",
        url_path="transcriber",
    ),
    st.Page(
        "views/voice.py",
        title="Speech synthesis · TTS",
        icon=":material/campaign:",
        url_path="voice",
    ),
    st.Page(
        "views/brain.py",
        title="Reasoning · LLM",
        icon=":material/neurology:",
        url_path="brain",
    ),
]

# The name goes in the sidebar header, above the navigation, which is where a
# brand belongs — written with `st.sidebar.title` it landed *under* the list of
# pages. Streamlit gives no API for that slot, so it is filled from the empty
# space `st.logo` would have used.
#
# And no `st.logo`: it used to point at a 1x1 transparent PNG on an external
# service, which showed up as a grey square and made every page load fetch an
# image over the network — in an app meant to run offline in Docker.
st.markdown(
    """
    <style>
      [data-testid="stSidebarHeader"] {
        align-items: flex-start; height: auto;
        padding-bottom: .9rem; margin-bottom: .4rem;
        border-bottom: 1px solid #ffffff14;
      }
      [data-testid="stLogoSpacer"] {
        display: flex; flex-direction: column; flex: 1; height: auto; width: auto;
      }
      [data-testid="stLogoSpacer"]::before {
        content: "fluent-speak"; font-size: 1.4rem; font-weight: 700; line-height: 1.25;
      }
      [data-testid="stLogoSpacer"]::after {
        content: "A voice assistant, measured module by module.";
        font-size: .78rem; opacity: .55; line-height: 1.3;
      }

      /* The section headings read as headings —spaced, small, in caps— and the
         links as a real menu: full-width rows that light up whole, not text with
         a stray highlight around the label. */
      [data-testid="stSidebarNav"] > div > div > span,
      [data-testid="stNavSectionHeader"] {
        font-size: .68rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: .07em; opacity: .45; margin: 1.1rem 0 .3rem;
      }
      [data-testid="stSidebarNavLink"] {
        border-radius: .45rem; padding: .4rem .6rem; margin: .1rem 0;
      }
      [data-testid="stSidebarNavLink"]:hover { background: #ffffff0f; }
      [data-testid="stSidebarNavLink"] span { font-size: .88rem; }

      /* Streamlit leaves 96px of air above the content and another block below,
         which on a page with no title is 96px of nothing at the top and a
         scrollbar at the bottom for something nobody can see. */
      [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; padding-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.navigation({"Application": APPLICATION, "Modules": MODULES}).run()
