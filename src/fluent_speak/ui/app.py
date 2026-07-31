"""Entry point of the interface.

Two sections, because they are two different kinds of thing: the **test bench**
is an archive — it already happened, it lives in versioned JSON, you look it up —
and **en vivo** is the application actually running.

Each page is its own script, so the heavy imports of one are not paid by the
other: dropping in to look at a table does not drag in the simulator or its
models.
"""

import streamlit as st

st.set_page_config(page_title="fluent-speak", page_icon="🎙️", layout="wide")

EN_VIVO = [
    st.Page("paginas/simulador.py", title="Simulador", icon="💬", url_path="simulador"),
]

BANCO = [
    st.Page("paginas/portada.py", title="Las cajas", icon="📦", url_path="cajas", default=True),
    st.Page(
        "paginas/transcriptor.py", title="Transcriptor · caja 2", icon="📝", url_path="transcriptor"
    ),
    st.Page("paginas/cerebro.py", title="Cerebro · caja 4", icon="🧠", url_path="cerebro"),
    st.Page("paginas/voz.py", title="Voz · caja 3", icon="🔊", url_path="voz"),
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
      [data-testid="stSidebarHeader"] { align-items: flex-start; height: auto; }
      [data-testid="stLogoSpacer"] {
        display: flex; flex-direction: column; flex: 1; height: auto; width: auto;
      }
      [data-testid="stLogoSpacer"]::before {
        content: "fluent-speak"; font-size: 1.4rem; font-weight: 700; line-height: 1.25;
      }
      [data-testid="stLogoSpacer"]::after {
        content: "Cuatro cajas, elegidas midiendo."; font-size: .8rem; opacity: .6;
      }
      /* Streamlit leaves 96px of air above the content, which on a page with no
         title is 96px of nothing. */
      [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.navigation({"En vivo": EN_VIVO, "Banco de pruebas": BANCO}).run()
