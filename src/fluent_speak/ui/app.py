"""Punto de entrada de la interfaz.

Dos secciones, porque son dos cosas de naturaleza distinta: el **banco de
pruebas** es archivo —ya ocurrió, está en JSON versionado, se consulta— y **en
vivo** es la aplicación funcionando.

Cada página es su propio script, así que los imports pesados de una no los paga
la otra: entrar a mirar una tabla no arrastra el simulador ni sus modelos.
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

st.logo("https://placehold.co/1x1/00000000/00000000.png")
st.sidebar.title("fluent-speak")
st.sidebar.caption("Cuatro cajas, elegidas midiendo.")

st.navigation({"En vivo": EN_VIVO, "Banco de pruebas": BANCO}).run()
