"""Two agents talking to each other, live.

The page loads no model at all: it requests the conversation over Redis and the
simulator — which lives in another process, with the GPU — picks it up and keeps
publishing the turns. Here they are only read.
"""

import base64
import html
import re

import pandas as pd
import streamlit as st

from fluent_speak.simulator import PANEL, PROFILES
from fluent_speak.ui.common import channel, word_diff

CUSTOM = "Custom"

# Only the name in the dropdown: Streamlit draws its options as plain text, so a
# description in there cannot be a second line in a lighter colour — only a
# longer string in the same one. It lives in its own column, and that column is
# editable: rewriting it is what makes an agent custom.
LABELS = [*PROFILES, CUSTOM]

# The two rioplatense voices that came first in the measurement, alternating so
# consecutive agents never sound the same. The rest are in RESULTS.md.
VOICES = [
    "es-AR-TomasNeural",
    "es-AR-ElenaNeural",
    "es-UY-MateoNeural",
    "es-UY-ValentinaNeural",
    "es-ES-AlvaroNeural",
    "es-ES-ElviraNeural",
]


# The listing shows the numbers `finish()` stored when the conversation closed.
# One still going has none of them, hence the dash instead of a misleading zero:
# a conversation that lost nothing has a WER of 0, and that is a result.
def _secs(value) -> str:
    return f"{value:.1f}s" if value else "—"


def _pct(value, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if value is not None else "—"


def _drift(values) -> str:
    """Whether the second half is understood worse than the first."""
    if not values or len(values) < 4:
        return "—"
    half = len(values) // 2
    first = sum(values[:half]) / half
    second = sum(values[half:]) / (len(values) - half)
    return "📈 rising" if second > first * 1.5 else "steady"


# No page title and no explanatory blurb on purpose: the two panels below —Chat
# and Conversaciones— already say what this is, and the header was eating the top
# of the screen on every load. It crept back in during the translation; it stays out.

# Blue to start, red to stop. Streamlit only ships one accent colour (`primary`),
# so the two buttons are painted by their `key`, which it turns into a
# `st-key-<key>` class on the wrapper.
st.markdown(
    """
    <style>
      .st-key-start button, .st-key-stop button { border: none; color: #fff; }
      .st-key-start button { background: #1f6feb; }
      .st-key-start button:hover { background: #1a5fd0; color: #fff; }
      .st-key-stop button { background: #d43f3f; }
      .st-key-stop button:hover { background: #b93333; color: #fff; }
      .st-key-stop button:disabled { background: #6b4040; color: #ffffff88; }
      .st-key-stop button { border: none; }
      /* The send arrow on the chat box is an action of yours, like starting one:
         it goes in the same blue as everything you set in motion. Red next to
         the box read as a warning. */
      [data-testid="stChatInputSubmitButton"] { background: #1f6feb; color: #fff; }
      [data-testid="stChatInputSubmitButton"]:hover { background: #1a5fd0; color: #fff; }
      [data-testid="stChatInputSubmitButton"]:disabled { background: #ffffff14; color: #ffffff55; }
      /* And the focus ring with it. This was written when the app ran on
         Streamlit's default accent, a coral red, and writing lit the box up like
         an error; the shipped theme is blue now, so this only pins it down. */
      [data-testid="stChatInput"] > div:focus-within { border-color: #1f6feb; }
      /* The delete button only turns red once a row is ticked: it swaps its key
         for that, so the rule only ever reaches the live one. */
      .st-key-delete-sel button { background: #d43f3f; border: none; color: #fff; }
      .st-key-delete-sel button:hover { background: #b93333; color: #fff; }

      /* Starting one and looking at the old ones are two different jobs, so
         they are two panels: lifted off the page background and with real air
         between them, not two boxes stuck together. */
      /* Barely off the page: the border does most of the work. The theme tone
         (#262730, the sidebar's) turned them into two slabs and the fields
         inside them disappeared. */
      .st-key-panel-chat {
        background: #181b22;
        border-color: #ffffff1f;
        border-radius: .6rem;
        /* Streamlit's bordered container brings almost none, and the content
           ended up glued to the edges. */
        padding: 1.25rem 1.25rem 1rem;
      }
      /* Header and footer marked off by a hairline, so each panel reads as a
         titled block with its action at the bottom. */
      .st-key-panel-chat h5 {
        border-bottom: 1px solid #ffffff1f;
        padding-bottom: .6rem;
        margin-bottom: 1rem;
      }
      /* Streamlit hangs an anchor link off every heading. On a panel title it is
         noise: there is nothing to link to. */
      .st-key-panel-chat h5 a { display: none; }
      /* A rule under the column names is what makes the rows below read as rows.
         The headings are buttons —that is how they sort— so they have to look
         like headings and not like a row of controls. */
      .st-key-list-head { border-bottom: 1px solid #ffffff1f; padding-bottom: .1rem; }
      [class*="st-key-sort-"] button {
        min-height: 0; padding: 0 .1rem; border: none; background: transparent;
        justify-content: flex-start;
      }
      [class*="st-key-sort-"] button p {
        font-size: .75rem; opacity: .6; font-weight: 400;
      }
      [class*="st-key-sort-"] button:hover p { opacity: 1; }
      /* Both bins —the one on a conversation row and the one on an agent card—
         look the same: Streamlit's own bordered button, hugging the right edge
         of its column. `width:100%` is the part that matters: the container
         shrinks to the button, so `flex-end` on its own had nothing to push
         against and the icon stayed on the left of its column. */
      [class*="st-key-remove-"], [class*="st-key-delete-"] {
        display: flex; justify-content: flex-end; width: 100%;
      }
      .st-key-list-foot {
        border-top: 1px solid #ffffff1f;
        padding-top: 1rem;
        margin-top: 1rem;
      }

      /* The tab strip gets the same frame the panels used to have, so the right
         column still reads as a block beside the chat. */
      [data-testid="stTabs"] {
        background: #181b22; border: 1px solid #ffffff1f; border-radius: .6rem;
        padding: .3rem 1.25rem 1rem;
      }
      [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: .3rem; border-bottom: 1px solid #ffffff1f; margin-bottom: 1rem;
      }

      /* The prompt is the row's name, so it starts on the left; Streamlit
         centres button text, which made the column look like a stack of buttons
         rather than a table. Every other column is a number, and numbers read
         better centred under their heading. */
      [class*="st-key-go-"] button { justify-content: flex-start; text-align: left; }
      /* The button wraps its label in two more flex boxes of its own, both
         centring; aligning only the button leaves the text in the middle. */
      [class*="st-key-go-"] button > div,
      [class*="st-key-go-"] button > div > span { justify-content: flex-start; }
      /* The thread, WhatsApp-style: each speaker on their own side, tight
         bubbles, and the metadata small enough not to compete with what was
         said. */
      .fs-row { display: flex; margin: .12rem 0; }
      /* Turn zero: neither of the two said it, so it is neither left nor right */
      .fs-open {
        margin: 0 auto .8rem; max-width: 88%; text-align: center;
        /* A hint of blue and no border, like the bubbles: it is yours, not
           theirs, and the blue is the same family as the button that started it. */
        background: #1f6feb26; border-radius: .6rem;
        padding: .5rem .8rem; font-size: .85rem; line-height: 1.35; white-space: pre-wrap;
      }
      /* The little label over the agents table: a heading without being one, and
         its "?" a bare icon rather than a boxed button */
      .fs-label {
        font-size: .78rem; font-weight: 600; opacity: .8; margin: 1rem 0 .1rem;
      }
      .st-key-help-agents { display: flex; justify-content: flex-end; }
      .st-key-help-agents button {
        min-height: 0; height: 1.3rem; width: 1.3rem; padding: 0; border: none;
        background: transparent; opacity: .45;
        display: flex; align-items: center; justify-content: center;
      }
      .st-key-help-agents button:hover { opacity: 1; background: transparent; }
      .st-key-help-agents button > div > div > span > span[data-testid="stIconMaterial"] {
        display: none;
      }
      /* The close is the opening's counterpart at the other end of the thread,
         in a neutral tone: the blue one is yours, this one is nobody's. */
      .fs-close { background: #ffffff0d; margin: .8rem auto 0; }
      .fs-open-tag {
        font-size: .68rem; text-transform: uppercase; letter-spacing: .04em;
        opacity: .45; margin-bottom: .25rem;
      }
      /* The bubble itself is a container, so the "?" can sit inside it on the
         metadata line. `margin-left: auto` is what sends B's to the right. */
      [class*="st-key-bub-"] {
        max-width: 78%;
        width: fit-content;
        padding: .45rem .7rem .35rem;
        border-radius: .85rem;
        background: #23272f;
        margin: .12rem 0;
      }
      [class*="st-key-bub-a-"] { border-top-left-radius: .2rem; }
      [class*="st-key-bub-b-"] {
        background: #1e3a32; border-top-right-radius: .2rem; margin-left: auto;
      }
      /* Three or more: nobody gets a side, so each one is told apart by a strip
         of colour down its left edge, the way a group chat does it. */
      [class*="st-key-bub-g"] { border-top-left-radius: .2rem; border-left: 3px solid; }
      [class*="st-key-bub-g0-"] { border-left-color: #4c8dff; }
      [class*="st-key-bub-g1-"] { border-left-color: #3fbf8f; }
      [class*="st-key-bub-g2-"] { border-left-color: #e0a33e; }
      [class*="st-key-bub-g3-"] { border-left-color: #c96fd4; }
      [class*="st-key-bub-g4-"] { border-left-color: #e0685f; }
      [class*="st-key-bub-g5-"] { border-left-color: #55c4d4; }
      [class*="st-key-bub-"] .fs-said { font-size: .89rem; line-height: 1.38; }

      /* The chat panel's header: title on the left, state of the conversation
         on the right, one rule under both. */
      .fs-chat-head {
        display: flex; align-items: baseline; justify-content: flex-end;
        margin: -.4rem 0 .8rem;
      }
      /* Room under the rule: with the state up in the header, the line sat right
         on top of the player and read as if it belonged to it. */
      .fs-chat-head h5 { border: none; margin: 0; padding: 0; }
      .fs-chat-status { font-size: .78rem; opacity: .75; text-align: right; }
      .fs-chat-head { margin-bottom: 1.4rem; }

      /* Inside the "?" popup: what the other one heard needs air before the
         chart, and none of the bubble's footer rules reach it —a popover is
         drawn outside the bubble, at the end of the document. */
      [data-testid="stPopoverBody"] .fs-heard {
        border: none; margin: 0 0 .9rem; padding: 0;
        font-size: .8rem; opacity: .8; line-height: 1.4;
      }

      /* The thread takes whatever the window has left instead of a fixed height:
         the point of the page is reading the conversation, and on a tall screen
         it was leaving half of it empty. What is subtracted is the chrome above
         and below — page padding, panel header and player.

         `max-height` and not `height`: Streamlit recomputes the container's
         height in JavaScript and overwrites whatever CSS says about it, so the
         Python side asks for a height nobody will ever reach and the cap is
         what does the work. */
      .st-key-thread,
      /* Streamlit wraps the container in a layout div that also carries the
         requested height; capping only the inner one left the panel stretched
         to 2000px around a thread of 589. */
      [data-testid="stLayoutWrapper"]:has(> .st-key-thread) {
        max-height: calc(100vh - 26rem);
        min-height: 22rem;
      }

      /* Which turn is sounding and the player on one line, and the player itself
         cut down: by default it is as tall as a paragraph. */
      .st-key-player-row { margin-bottom: .5rem; }
      .st-key-player-row [data-testid="stHorizontalBlock"] { align-items: center; gap: .6rem; }
      .st-key-player-row [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
      .st-key-player-row .fs-heard { font-size: .72rem; opacity: .55; }
      .st-key-player-row audio { height: 2rem; width: 100%; }
      .st-key-player-row [data-testid="stAudio"] { margin: 0; }
      /* The footer on one line: the two icons hugging the left, the metadata
         right beside them, everything centred on the same axis. Streamlit sizes
         its columns by ratio, so the icon ones are pinned to their content —
         otherwise the "?" floats in the middle of a column of its own. */
      [class*="st-key-bub-"] [data-testid="stHorizontalBlock"] {
        gap: .3rem; align-items: center; flex-wrap: nowrap;
        justify-content: flex-end;
        margin-top: .3rem; border-top: 1px solid #ffffff14; padding-top: .3rem;
      }
      /* Every column shrinks to its content and the row pushes the lot to the
         right edge: the two icons and the times as one block, not an icon
         stranded on one side and the numbers on the other. */
      /* Each column is a flex box that centres whatever is inside it. Streamlit
         wraps the content of a column in a block of its own, and that block is
         what ignored the row's centring and left the text below the icons. */
      [class*="st-key-bub-"] [data-testid="stColumn"] {
        width: auto; flex: 0 0 auto; min-width: 0;
        display: flex; align-items: center;
      }
      [class*="st-key-bub-"] [data-testid="stColumn"] > div {
        display: flex; align-items: center; width: 100%;
      }
      /* Play and how long the turn took on the left; the "?" and the breakdown
         at the other end. The `auto` margin on the second column is what opens
         the gap between the two groups. */
      [class*="st-key-bub-"] [data-testid="stColumn"]:nth-child(2) { margin-right: auto; }
      [class*="st-key-bub-"] [data-testid="stColumn"] > div { gap: 0; }
      [class*="st-key-bub-"] button {
        min-height: 0; height: 1.15rem; width: 1.15rem; padding: 0; display: flex;
        align-items: center; justify-content: center;
        border: none; background: transparent; opacity: .45;
      }
      [class*="st-key-bub-"] button:hover { opacity: .95; background: transparent; }
      [class*="st-key-bub-"] button span { font-size: 1rem; line-height: 1; }
      /* The popover hangs a chevron off its trigger. On an icon the size of a
         letter it doubles the width and says nothing. It sits one level above
         the icon itself, which is how it can be hidden without hiding both. */
      [class*="st-key-bub-"] button > div > div > span > span[data-testid="stIconMaterial"] {
        display: none;
      }
      /* The metadata is a block of text next to two icons: without this it sits
         on the baseline of its own paragraph box, well below them. */
      /* THE reason the footer text sat below the icons: Streamlit gives every
         markdown container a `margin-bottom: -16px` to pull whatever follows it
         upwards. Against a 13px line that leaves the column with zero height, so
         there is nothing for the flex to centre and the text hangs below. */
      [class*="st-key-bub-"] [data-testid="stHorizontalBlock"]
        [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
      [class*="st-key-bub-"] .fs-heard {
        border: none; margin: 0; padding: 0; line-height: 1.15;
      }
      [class*="st-key-bub-"] .fs-times { text-align: right; }
      .fs-a { justify-content: flex-start; }
      .fs-b { justify-content: flex-end; }
      .fs-bubble {
        max-width: 78%;
        padding: .45rem .7rem .4rem;
        border-radius: .85rem;
        background: #23272f;
        font-size: .89rem;
        line-height: 1.38;
      }
      .fs-a .fs-bubble { border-top-left-radius: .2rem; }
      .fs-b .fs-bubble { background: #1e3a32; border-top-right-radius: .2rem; }
      .fs-meta { font-size: .7rem; opacity: .5; margin-bottom: .1rem; }
      /* No rule of its own: this class started life as the foot of an HTML
         bubble and its border followed it into the player row, where it drew a
         line over the top of the audio that belonged to nothing. */
      .fs-heard { font-size: .7rem; opacity: .5; }
      .fs-heard s { opacity: .7; }

      .st-key-panel-list [data-testid="stCaptionContainer"] { text-align: center; }
      .st-key-panel-list [data-testid="stColumn"]:first-child
        [data-testid="stCaptionContainer"] { text-align: left; }
    </style>
    """,
    unsafe_allow_html=True,
)

c = channel()
if not c.available:
    st.error(
        "The channel is missing. The simulator publishes turns on Redis and this page "
        "reads them. Bring it up with `docker compose up -d redis`.",
        icon="🔌",
    )
    st.stop()


# ── Which conversation am I looking at ──────────────────────────────

c.sweep()  # in case one was left half-deleted by a previous session
# And close the ones left as "running" with nobody running them: otherwise the
# channel thinks it is busy and refuses to start any new one
if rescued := c.rescue_stale():
    st.warning(
        f"Closed {len(rescued)} conversation(s) left half-done because the simulator "
        "restarted. You can start another one now.",
        icon="🧹",
    )
saved = c.conversations()
# `""` means "I asked for an empty chat" and `None` means "I have not chosen":
# telling them apart is what makes «Nuevo chat» work. With a single value the
# fallback below reopened the last conversation on the very next pass, so the
# button looked like it did nothing — and reloading the page did the same.
chosen = st.session_state.get("conv")
if chosen is None:
    chosen = c.current() or (saved[0]["id"] if saved else "")
    st.session_state["conv"] = chosen
elif chosen and chosen not in {x["id"] for x in saved}:
    # The one being looked at was deleted, or its TTL ran out
    chosen = ""
    st.session_state["conv"] = chosen


def _forget_viewed() -> None:
    for key in ("turns_seen", "audios", "_watching", "_track", "_track_since", "_last_state"):
        st.session_state.pop(key, None)


# The thread on the left, where reading starts, and the controls on the right.
# The right-hand column is not much narrower: it holds the whole form and the
# table of agents, and those have to be readable.
busy_now = c.busy()
CHAT, LISTING_COL = st.columns([1.9, 1.6], gap="medium")

# Left, the conversation and the box to talk into it. Right, everything that is
# configuration: who the agents are, how long they go on for, and what has
# already been run. The opening line is no longer a field in a form — it is what
# you type into the chat, which is what a chat is for.
PANEL_CHAT = CHAT.container(border=True, key="panel-chat")
CHAT_HEAD = PANEL_CHAT.container()
# The box to talk into goes above the thread, not below it: the thread grows
# downwards and scrolls inside itself, so an input underneath drifted further
# from the title with every turn.
CHAT_INPUT = PANEL_CHAT.container()
CHAT_BODY = PANEL_CHAT.container()

# `Channel.state("")` falls back to `current()`, so an empty selection has to be
# short-circuited here or «Nuevo chat» reopens the very conversation it closed.
current_state = c.state(chosen) if chosen else {}

with CHAT_HEAD:
    title_col, clear_col = st.columns([5, 3], vertical_alignment="center")
    title_col.markdown("##### Chat")
    # One button that says what pressing it does now. While they are talking the
    # only thing you want is to stop them —and stopping does not clear the
    # thread, or you would lose what they had just said—; once it is over, the
    # same button empties the panel for the next one.
    live = bool(busy_now and chosen)
    stopping_now = current_state.get("state") == "stopping"
    if clear_col.button(
        "Stopping…" if stopping_now else ("Stop" if live else "New chat"),
        icon=":material/stop:" if live else ":material/add_comment:",
        key="stop" if live else "new",
        width="stretch",
        disabled=stopping_now,
    ):
        if live:
            c.ask_stop(chosen)
            if not c.alive():
                # Nobody is running it: stopping means closing it, not waiting
                # for it to find out
                c.finish({"error": "stopped by hand"}, chosen)
        else:
            st.session_state["conv"] = ""
            _forget_viewed()
        st.rerun()

# Three tabs and not three stacked panels: you never look at more than one at a
# time, and stacked they made the right-hand column grow far past the chat.
# Streamlit runs every tab on every pass —it only hides the inactive ones with
# CSS— so this buys space, not work: fine here, where none of them loads a model.
LISTING, PANEL_AGENTS, PANEL_SETTINGS = LISTING_COL.tabs(["Conversations", "Agents", "Settings"])

running = c.running(chosen) if chosen else False
queued = current_state.get("state") == "queued"
stopping = current_state.get("state") == "stopping"

# ── Who is at the table ─────────────────────────────────────────────

# One card per agent instead of a table: a table with ten rows of long text is
# unreadable in a column, and each card can carry its own delete without
# Streamlit needing a column of buttons, which it does not have.
if "table_rows" not in st.session_state:
    # The research panel comes set up: the four questions an idea has to survive,
    # one to each agent. Two agents were never a panel — the same pair of
    # questions came round every turn.
    st.session_state["table_rows"] = [
        {"n": i, "Profile": name, "What it does": PROFILES[name], "Voice": VOICES[i % len(VOICES)]}
        for i, name in enumerate(PANEL)
    ]
    st.session_state["table_next"] = len(PANEL)


def _new_agent() -> dict:
    """The first profile and the first voice nobody is using yet."""
    used = {f["Profile"] for f in st.session_state["table_rows"]}
    voices_taken = {f["Voice"] for f in st.session_state["table_rows"]}
    profile = next((e for e in LABELS if e not in used and e != CUSTOM), LABELS[0])
    number = st.session_state.get("table_next", len(st.session_state["table_rows"]))
    st.session_state["table_next"] = number + 1
    return {
        "n": number,
        "Profile": profile,
        "What it does": PROFILES.get(profile, ""),
        "Voice": next((v for v in VOICES if v not in voices_taken), VOICES[0]),
    }


with PANEL_AGENTS, st.container(key="panel-agents"):
    _, add_col = st.columns([3, 2], vertical_alignment="center")
    if add_col.button(
        "Add agent",
        icon=":material/add:",
        width="stretch",
        disabled=running or queued or len(st.session_state["table_rows"]) >= 10,
    ):
        st.session_state["table_rows"].append(_new_agent())
        st.rerun()

    locked = running or queued
    # Two per row: ten agents are five rows instead of ten, and each card still
    # has room for the profile dropdown. Three per row measured 322px on a wide
    # window — and about 230px on a normal laptop, where the longest profile in
    # the catalogue no longer fits in its picker.
    row_cols = []
    for position, card in enumerate(st.session_state["table_rows"]):
        if position % 2 == 0:
            row_cols = st.columns(2, gap="small")
        # The key is the agent's own number and not its position: deleting the
        # second of three would otherwise shift every key below it and Streamlit
        # would hand the wrong values to the wrong card.
        tag = card["n"]
        with row_cols[position % 2], st.container(border=True, key=f"card-{tag}"):
            name_col, bin_col = st.columns([4, 1], vertical_alignment="center")
            name_col.markdown(f"**Agente {position + 1}**")
            if bin_col.button(
                "",
                icon=":material/delete:",
                key=f"remove-{tag}",
                help="Remove this agent",
                disabled=locked or len(st.session_state["table_rows"]) <= 1,
            ):
                st.session_state["table_rows"].pop(position)
                st.rerun()

            profile = st.selectbox(
                "Profile",
                LABELS,
                index=LABELS.index(card["Profile"]) if card["Profile"] in LABELS else 0,
                key=f"profile-{tag}",
                disabled=locked,
            )
            # Changing the profile refills the description: otherwise you would
            # pick one and keep the text of the previous
            if profile != card["Profile"]:
                card["Profile"] = profile
                card["What it does"] = PROFILES.get(profile, "")
                st.session_state.pop(f"detail-{tag}", None)
                st.rerun()

            card["Voice"] = st.selectbox(
                "Voice",
                VOICES,
                index=VOICES.index(card["Voice"]) if card["Voice"] in VOICES else 0,
                key=f"voice-{tag}",
                disabled=locked,
            )
            detail = st.text_area(
                "Detail",
                card["What it does"],
                height=110,
                key=f"detail-{tag}",
                disabled=locked,
                help="This is what gets appended to the system prompt. Rewrite it and "
                "the agent becomes «Custom».",
            )
            if detail != card["What it does"]:
                card["What it does"] = detail
                card["Profile"] = CUSTOM

personas = [
    f"Te llamás Agente {i + 1}. {(f['What it does'] or '').strip()}"
    for i, f in enumerate(st.session_state["table_rows"])
]
voices = [f["Voice"] for f in st.session_state["table_rows"]]

# ── How long, and how it stops ──────────────────────────────────────

with PANEL_SETTINGS, st.container(key="panel-settings"):
    how_many, audio = st.columns(2, vertical_alignment="bottom")
    turns = how_many.number_input(
        "Maximum iterations",
        0,
        2000,
        20,
        step=2,
        disabled=locked,
        help="How many turns in total, counting everyone. **Zero means no limit**: they "
        "keep going until you press Stop.",
    )
    continuous = (
        audio.selectbox(
            "Automatic audio",
            ("Yes", "No"),
            index=1,
            help="Plays what they say one after another, without pressing play.",
        )
        == "Yes"
    )
    # No expander: three fields do not need to be hidden, and folded away you
    # could not tell whether the nudge was on without going in to look.
    nudge = st.number_input(
        "Nudge every N turns",
        0,
        30,
        6,
        disabled=locked,
        help="Every so many turns the speaker is slipped an invisible note to change "
        "course. It does not say what to talk about, only to stop going in circles. "
        "Zero turns it off.",
    )
    stop_phrase = st.text_input(
        "End when they say",
        "IDEA ELEGIDA",
        disabled=locked,
        help="If a turn contains this phrase, the conversation ends there. Empty turns it off.",
    )
    model = st.text_input(
        "One model for everyone",
        "",
        disabled=locked,
        placeholder="defaults to the one in config/brain.toml",
    )

# ── What has been run ───────────────────────────────────────────────

with LISTING, st.container(key="panel-list"):
    # Rows made of buttons and not an `st.dataframe`: its table only ever reacts
    # to the tick in the first column —in single-row mode too— and a list you
    # cannot open is useless. The sorting it gave for free is a picker of its own.
    if not saved:
        st.caption("None yet.")
    else:
        # The sort lives in the column headings, which is where you look for it
        # in a table. A dropdown above it was a second place to learn.
        COLUMNS = [
            ("Prompt", "id", 6),
            ("Iter.", "turns_done", 1.3),
            ("Typical", "median_turn_s", 1.5),
            ("Worst", "worst_turn_s", 1.2),
            ("Lost", "mean_wer", 1.5),
            ("Repeat", "repetition", 1.5),
            ("Drift", "drift", 1.5),
            ("", None, 1),
        ]
        sort_by = st.session_state.setdefault("orden_col", "id")
        descending = st.session_state.setdefault("orden_desc", True)

        def _sort_key(conv, field):
            if field == "drift":
                return _drift(conv.get("drift"))
            value = conv.get(field)
            return 0 if value is None else value

        ordered = sorted(saved, key=lambda x: _sort_key(x, sort_by), reverse=descending)

        head = st.container(key="list-head")
        for col, (name_col, field, _peso) in zip(
            head.columns([p for _, _, p in COLUMNS], vertical_alignment="bottom"),
            COLUMNS,
            strict=True,
        ):
            if not field:
                continue
            arrow = (" ↓" if descending else " ↑") if field == sort_by else ""
            if col.button(
                f"{name_col}{arrow}",
                key=f"sort-{field}",
                type="tertiary",
                width="stretch",
                help="Sort by this column",
            ):
                # Clicking the column you are already on flips the direction
                st.session_state["orden_desc"] = not descending if field == sort_by else True
                st.session_state["orden_col"] = field
                st.rerun()

        for conv in ordered:
            ident = conv["id"]
            cells = st.columns([peso for _, _, peso in COLUMNS], vertical_alignment="center")
            text_col, iters, typical, worst, lost, repeat, drift_col, bin_col = cells

            label = (conv.get("opening") or "no opening").strip().replace("\n", " ")[:34]
            if text_col.button(
                f"**{label}**" if ident == chosen else label,
                key=f"go-{ident}",
                width="stretch",
                type="tertiary",
                help=ident,
            ):
                st.session_state["conv"] = ident
                _forget_viewed()
                st.rerun()

            iters.caption(str(conv.get("turns_done", 0)))
            typical.caption(_secs(conv.get("median_turn_s")))
            worst.caption(_secs(conv.get("worst_turn_s")))
            lost.caption(_pct(conv.get("mean_wer")))
            repeat.caption(_pct(conv.get("repetition"), 0))
            drift_col.caption(_drift(conv.get("drift")))

            if bin_col.button(
                "", icon=":material/delete:", key=f"delete-{ident}", help="Delete this one"
            ):
                c.delete(ident)
                st.session_state["conv"] = ""
                _forget_viewed()
                st.rerun()

# ── Talking to them ─────────────────────────────────────────────────

# The opening goes into the chat, with its own send button, and the same box is
# what starts the conversation. There is no separate form any more.
# The box is only open on an empty chat: once a conversation is on screen —running
# or already over— writing into it would start another one on top of the thread
# you are reading. «Nuevo chat» is what clears it and gives the box back.
opening = CHAT_INPUT.chat_input(
    "Press «New chat» to start another one."
    if chosen
    else "They have not spoken yet. Throw them a line and see what they do.",
    disabled=bool(chosen) or bool(busy_now),
    key="chat_box",
)

if opening and opening.strip():
    if not c.request(
        {
            "opening": opening,
            "turns": turns,
            "model": model,
            # One entry per agent, paired by position with the other list
            "personas": personas,
            "voices": voices,
            "nudge": nudge,
            "stop_phrase": stop_phrase,
        }
    ):
        CHAT.warning("One is already running. Wait for it to finish, or stop that one.")
    else:
        _forget_viewed()
        st.session_state["conv"] = c.current()
        st.rerun()


def _resync_if_state_changed() -> None:
    """Force a full rerun on every change of state, not only when it ends.

    The fragment repaints the thread by itself, but the controls, the mark in
    the list and the form are drawn by the main script, which only runs again
    on a full rerun. Without this the thread said "En marcha" while the list
    still showed ⏳ and Arrancar stayed enabled — which is exactly what made
    starting and stopping feel broken.
    """
    now = (c.state(chosen).get("state") if chosen else "") or "—"
    if st.session_state.get("_last_state") != now:
        # Stored before asking for the rerun: otherwise the next pass sees the
        # same difference again and the page reruns in a loop
        st.session_state["_last_state"] = now
        st.rerun(scope="app")


# ── The thread ──────────────────────────────────────────────────────


def _paint() -> None:
    # The controls above (Arrancar / Parar / Nueva) are drawn by the main script,
    # which only runs on a full rerun. This fragment refreshes on its own, so
    # when a conversation ends the thread shows it within a second while the form
    # stays disabled until the user happens to click something. Asking for an
    # app-scoped rerun the moment the active state flips is what keeps the two in
    # sync — it is the whole reason start/stop/restart felt broken.
    _resync_if_state_changed()

    from fluent_speak.simulator import Turn, summarize

    state = c.state(chosen) if chosen else {}
    seen: list = st.session_state.setdefault("turns_seen", [])
    audios: dict = st.session_state.setdefault("audios", {})

    # Switching conversation in the selector must not mix the turns of one with
    # those of another
    if st.session_state.get("_watching") != chosen:
        st.session_state["_watching"] = chosen
        seen.clear()
        audios.clear()

    # If the list shrank, a new conversation was started
    if (c.count(chosen) if chosen else 0) < len(seen):
        seen.clear()
        audios.clear()

    # Only what is new: pulling all twenty turns with their audio on every
    # refresh meant megabytes per poll, and it fell over with the voices that
    # return WAV
    for raw in c.turns(since=len(seen), ident=chosen) if chosen else []:
        turn = Turn(**raw)
        if turn.audio_b64:
            audios[turn.number] = (base64.b64decode(turn.audio_b64), turn.audio_format)
        turn.audio_b64 = ""
        seen.append(turn)

    # The audio kept in memory is bounded too: in an unlimited conversation,
    # keeping every byte of the session does not end well
    if len(audios) > 60:
        for number in sorted(audios)[:-60]:
            audios.pop(number, None)

    if state.get("state") == "queued":
        _chat_head("⏳ <b>Requested</b>")
        st.info("Waiting for the simulator to pick it up…", icon="⏳")
        if not c.pending():
            st.caption("Someone has taken it.")
        else:
            st.caption(
                "If it is slow, check the service is running: `docker compose up -d simulator`"
            )
        return

    if not seen:
        # Between the simulator taking the job and publishing the first turn there
        # are several seconds —loading the model, thinking, speaking, hearing— in
        # which the state is already "running" and there is still nothing to show.
        # Falling through to the empty state there told you to write a phrase you
        # had just written, with the button already saying Detener.
        if state.get("state") in ("running", "stopping"):
            _chat_head("⏺ <b>Starting</b>")
            st.info(
                "Preparing the first turn. Between thinking, speaking and listening "
                "back, the first one takes a few seconds longer than the rest.",
                icon="⏳",
            )
        else:
            # Nothing to say here: the empty state is the placeholder of the box
            # above, where you are going to type anyway
            _chat_head("")
        return

    summary = summarize(seen)

    # Status and metrics on a single line of small text. Four `st.metric` cards
    # ate half the screen to say four numbers, and what has to dominate here is
    # the chat.
    # While it is alive the state goes in the header, because that is where you
    # look without scrolling. Once it is over it stops being state and becomes
    # an event in the conversation, so it is a bubble at the end of the thread —
    # the counterpart of the opening line at the top.
    cap = state.get("turns") or 0
    live_now = state.get("state") in ("running", "stopping")
    if state.get("state") == "stopping":
        _chat_head(f"⏹ <b>Stopping</b> · finishes turn {len(seen)} and closes")
    elif state.get("state") == "running":
        of_how_many = f" of {cap}" if cap else " · no limit"
        _chat_head(f"⏺ <b>Running</b> · turn {len(seen)}{of_how_many}")
    else:
        _chat_head("")

    # A height nobody reaches: the CSS caps it to what the window has left
    with st.container(height=2000, border=True, key="thread"):
        # The opening goes inside the thread, at the top: it is turn zero, and
        # reading the conversation without it you cannot tell where it came from
        if opening_text := state.get("opening"):
            st.markdown(
                '<div class="fs-open"><div class="fs-open-tag">Opening line</div>'
                f"{html.escape(opening_text)}</div>",
                unsafe_allow_html=True,
            )
        for turn in seen:
            _turn_bubble(turn, audios.get(turn.number), state, muted=continuous)

        if not live_now:
            why = state.get("error")
            st.markdown(
                '<div class="fs-open fs-close">'
                f'<div class="fs-open-tag">Finished · {len(seen)} turns</div>'
                f"{html.escape(why) if why else 'This is as far as they got.'}</div>",
                unsafe_allow_html=True,
            )

    # Under the thread, not over it: it is a control over what you have already
    # read, and up top it stood between the title and the conversation. It is
    # always there — with automatic playback it chains the turns on its own,
    # without it it waits on the last one for you to press play.
    _chained_player(seen, audios, auto=continuous)

    if summary.turns:
        # Everything measurable about the conversation in one place, folded away:
        # it is worth a look once, at the end, and open by default it pushed the
        # last turns off the screen every time.
        warn = " ⚠️" if summary.drifting else ""
        with st.expander(f"How the conversation went{warn}", expanded=False):
            for col, (label_text, value) in zip(
                st.columns(4),
                (
                    ("Typical turn", f"{summary.median_turn_s:.1f}s"),
                    ("Worst turn", f"{summary.worst_turn_s:.1f}s"),
                    ("Lost on hearing", f"{summary.mean_wer:.1%}"),
                    ("Repetition", f"{summary.repetition:.0%}"),
                ),
                strict=True,
            ):
                col.metric(label_text, value)

            if summary.drifting:
                st.warning(
                    "The second half is understood worse than the first: an early "
                    "misunderstanding is being dragged through the rest of the talk.",
                    icon="⚠️",
                )
            if summary.turns > 2:
                st.caption("Each point is a turn. If the line rises, the talk is degrading.")
                st.line_chart(
                    pd.DataFrame({"lost": summary.drift}, index=range(1, summary.turns + 1))
                )


def _chained_player(seen: list, audios: dict, auto: bool = True) -> None:
    """Chain the turns through a single player, without an iframe.

    This can NOT live in a custom HTML component, which is where it used to be:
    components are drawn inside an iframe, and the browser only lets audio play
    without explicit permission in the document where a click happened. The click
    on "Arrancar" happens on the page, not inside the iframe, so in there the
    audio stayed mute forever.

    With `st.audio` the player belongs to the main document, inherits that
    permission and plays. The chaining is done in Python: it knows how long each
    turn lasts, so it knows when the next one is due.
    """
    import time

    tracks = [t for t in seen if t.number in audios]
    if not tracks:
        return

    # A bubble asked for its turn: the player jumps there instead of following on.
    # It works with automatic playback off too — pressing play on a bubble is an
    # explicit request, and it plays.
    requested = st.session_state.pop("_track_turn", None)
    if requested:
        for i, t in enumerate(tracks):
            if t.number == requested:
                st.session_state["_track"] = i
                break

    paused = st.session_state.get("_pausado", False)

    if not auto:
        # No chaining: it stays where it was left, or on the last turn
        index = min(st.session_state.get("_track", len(tracks) - 1), len(tracks) - 1)
        current = tracks[index]
        # Rebuilding the element without autoplay is what stops it: there is no
        # way to reach into the browser's player from here
        _player_row(
            f"turn {current.number} · {current.actor}",
            audios[current.number],
            autoplay=bool(requested) and not paused,
        )
        st.session_state["_sounding"] = None if paused else current.number
        return

    index = st.session_state.get("_track", 0)
    index = min(index, len(tracks) - 1)
    since = st.session_state.get("_track_since")
    if since is None:
        st.session_state["_track_since"] = since = time.monotonic()

    # Did the one playing finish? Then the next one goes
    while index < len(tracks) - 1:
        duration = tracks[index].audio_s or 4.0
        if time.monotonic() - since < duration:
            break
        index += 1
        since = time.monotonic()
    st.session_state["_track"] = index
    st.session_state["_track_since"] = since

    current = tracks[index]
    remaining = len(tracks) - index - 1
    # The same bytes in the same place: Streamlit reuses the element and the
    # audio keeps playing across refreshes. It is only rebuilt when the turn
    # changes.
    _player_row(
        f"turn {current.number} · {current.actor}"
        + (f" · {remaining} queued" if remaining else " · up to date"),
        audios[current.number],
        autoplay=not paused,
    )
    st.session_state["_sounding"] = None if paused else current.number


def _player_row(label: str, audio: tuple, autoplay: bool) -> None:
    """Which turn is sounding and the player, side by side.

    One above the other they took two rows at the top of the thread for what is
    one line of information.
    """
    blob, audio_format = audio
    row = st.container(key="player-row")
    # The label takes what it needs and the player gets the rest: it is the one
    # you have to be able to aim at
    text_col, player = row.columns([1, 5], vertical_alignment="center")
    text_col.markdown(f'<div class="fs-heard">▶ {html.escape(label)}</div>', unsafe_allow_html=True)
    player.audio(blob, format=f"audio/{audio_format}", autoplay=autoplay)


def _chat_head(status: str) -> None:
    """The state of the conversation, under the panel's title.

    Only the state, not the title: the title lives in the main script, with the
    buttons. This one is drawn from inside the fragment so the numbers keep up
    with the turns instead of freezing until the next full rerun.
    """
    if not status:
        # Nothing to say: an empty div still takes its margin, and that was the
        # gap under the input box on a finished conversation
        return
    st.markdown(
        f'<div class="fs-chat-head"><div class="fs-chat-status">{status}</div></div>',
        unsafe_allow_html=True,
    )


def _diff_html(said: str, heard: str) -> str:
    """`word_diff` speaks markdown; inside a bubble of raw HTML it has to be HTML."""
    safe = html.escape(word_diff(said, heard))
    safe = re.sub(r"~~(.+?)~~", r"<s>\1</s>", safe)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)


def _turn_bubble(turn, audio, state, muted: bool = False) -> None:
    """One turn as a chat bubble.

    With two agents they face each other, one to a side, which is how a
    conversation between two reads. From three on there are no sides left, so
    everyone goes to the left with a colour of their own — the way a group chat
    does it — and the name carries the weight.

    The bubble is a real `st.container` and not a block of HTML, because the "?"
    that opens the breakdown is a Streamlit widget and a widget cannot live
    inside markup written by hand. The container is what lets the icon sit on the
    metadata line, inside the bubble.

    `st.chat_message` is not used for the same reason it never was: it always
    lands on the left, with an avatar and a good deal of padding, and twenty of
    those made the thread enormous.
    """
    table = state.get("actors") or [state.get("a", "Agente 1"), state.get("b", "Agente 2")]
    who = table.index(turn.actor) if turn.actor in table else 0
    # Two: one on each side. More: everybody on the left, told apart by colour.
    side = ("a", "b")[who] if len(table) == 2 else f"g{who % 6}"

    if not turn.said.strip():
        st.warning(f"{turn.actor} answered nothing. The conversation stops here.")
        return

    # Whoever speaks next is the one who heard it: the audio goes into their ear
    other = table[(who + 1) % len(table)] if len(table) > 1 else turn.actor
    if turn.wer > 0:
        heard = f"{other} heard: {_diff_html(turn.said, turn.understood)} · lost {turn.wer:.1%}"
    else:
        heard = f"{other} heard all of it, losing nothing."

    with st.container(key=f"bub-{side}-{turn.number}"):
        st.markdown(
            f'<div class="fs-meta">{html.escape(turn.actor)} · #{turn.number}</div>'
            f'<div class="fs-said">{html.escape(turn.said)}</div>',
            unsafe_allow_html=True,
        )
        # play · how long the turn took ····· ? · the breakdown
        play, total, help_col, text_col = st.columns([1, 3, 1, 20], vertical_alignment="center")
        total.markdown(f'<div class="fs-heard">{turn.total_s:.1f}s</div>', unsafe_allow_html=True)
        # One player for the whole thread, up top, and a play button per bubble
        # that points it at this turn. Twenty real players would be twenty audio
        # blobs redrawing themselves every second, and none of them would know
        # which turn is sounding.
        # No `help` on it: Streamlit's tooltip stays up after the click, sitting
        # over the next bubble until you move the mouse away
        sounding = st.session_state.get("_sounding") == turn.number
        if audio and play.button(
            "",
            icon=":material/pause:" if sounding else ":material/play_arrow:",
            key=f"play-{turn.number}",
        ):
            if sounding:
                st.session_state["_pausado"] = True
            else:
                st.session_state["_track_turn"] = turn.number
                st.session_state["_pausado"] = False
                st.session_state.pop("_track_since", None)
            st.rerun(scope="app")
        with help_col.popover("", icon=":material/help:", help="How it reached the other one"):
            st.markdown(f'<div class="fs-heard">{heard}</div>', unsafe_allow_html=True)
            # In the order the turn actually happens: it hears the other one,
            # thinks, and then speaks
            st.bar_chart(
                pd.DataFrame(
                    {"seconds": [turn.listen_s, turn.think_s, turn.speak_s]},
                    index=["listen", "think", "speak"],
                ),
                horizontal=True,
            )
            st.caption(f"It was handed: _{turn.heard}_")
        # Only the times stay on the line, pushed to the far edge: what the other
        # one understood is a paragraph, and a paragraph does not belong in a
        # footer of one line.
        text_col.markdown(
            f'<div class="fs-heard fs-times">listen {turn.listen_s:.1f}s · think '
            f"{turn.think_s:.1f}s · speak {turn.speak_s:.1f}s</div>",
            unsafe_allow_html=True,
        )

    # No player of its own: the play button in the footer points the one above
    # the thread at this turn, which is the whole reason it is there


# The auto-refresh turns itself off when there is nothing left to wait for:
# hammering Redis every two seconds forever makes no sense.
# With "escuchar seguido" it has to keep refreshing even after the conversation
# has ended: the refresh is what advances the queue to the next turn.
was_active = running or queued
_active = was_active
_queued_audio = continuous and chosen and st.session_state.get("_track", 0) + 1 < c.count(chosen)
_every = 1 if (_active or _queued_audio) else None
with CHAT_BODY:
    st.fragment(run_every=_every)(_paint)()

if _active and chosen and not c.running(chosen) and not c.pending():
    # A fragment cannot re-evaluate its own decorator: a full run of the script
    # is needed for run_every to become None
    st.rerun()
