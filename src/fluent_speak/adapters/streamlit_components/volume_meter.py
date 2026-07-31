"""Componente de medidor de volumen (VU meter) para Streamlit.

Muestra el nivel de input del micrófono en tiempo real usando Web Audio API
en el navegador. Es puramente visual — no necesita enviar datos a Python.

Uso:
    from fluent_speak.adapters.streamlit_components.volume_meter import render_volume_meter
    render_volume_meter("mic")
"""

from __future__ import annotations

import streamlit as st

# Alto del iframe del componente, en píxeles. Compacto para caber en el sidebar.
_COMPONENT_HEIGHT = 60


def render_volume_meter(key: str) -> None:
    """Renderiza un medidor de volumen del micrófono en el navegador.

    El componente accede al micrófono via navigator.mediaDevices.getUserMedia
    y muestra un VU meter animado con colores dinámicos. Si el navegador bloquea
    el micrófono dentro del iframe, el medidor muestra "Mic denegado" y el resto
    de la app sigue funcionando.

    Es una referencia visual del micrófono del navegador; el audio que se
    transcribe lo captura el servidor, así que sirve para comprobar que hablás
    lo bastante alto, no para saber qué está oyendo la app.

    Args:
        key: Identificador único para este medidor (evita conflictos si hay múltiples).
    """
    # st.markdown descarta <script>, así que el componente va en un iframe propio
    st.iframe(
        f"""
<style>
/* El body del iframe trae 8px de margen por defecto y dejaba el recuadro más
   estrecho que los paneles de al lado. */
html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
}}
*, *::before, *::after {{
    box-sizing: border-box;
}}
#vu-meter-box-{key} {{
    background: #1a1d2e;
    border-radius: 8px;
    padding: 8px 10px;
    margin: 0;
    width: 100%;
    border: 1px solid #2a2d3e;
}}
.vu-bar-track {{
    width: 100%;
    height: 14px;
    background: #2a2d3e;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
    margin-bottom: 8px;
}}
.vu-bar-fill {{
    height: 100%;
    width: 0%;
    border-radius: 5px;
    transition: background 0.15s ease;
    background: linear-gradient(90deg, #00c853 0%, #69f0ae 40%, #ffd600 70%, #ff1744 100%);
}}
.vu-info {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: #868593;
    font-family: monospace;
}}
.vu-icon {{
    font-size: 15px;
    transition: transform 0.1s ease;
}}
</style>

<div id="vu-meter-box-{key}">
    <div class="vu-bar-track">
        <div class="vu-bar-fill" id="vu-fill-{key}"></div>
    </div>
    <div class="vu-info">
        <span class="vu-icon" id="vu-icon-{key}">🎤</span>
        <span id="vu-text-{key}">Sin actividad</span>
        <span id="vu-pct-{key}">0%</span>
    </div>
</div>

<script>
(function() {{
    const k = {key!r};
    let stream = null;
    let analyser = null;
    let rafId = null;
    let level = 0;
    let isStarted = false;

    async function startMic() {{
        if (isStarted) return;
        try {{
            stream = await navigator.mediaDevices.getUserMedia({{ audio: true, video: false }});
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const source = ctx.createMediaStreamSource(stream);
            analyser = ctx.createAnalyser();
            analyser.fftSize = 2048;
            analyser.smoothingTimeConstant = 0.3;
            source.connect(analyser);

            const bufLen = analyser.frequencyBinCount;
            const data = new Uint8Array(bufLen);
            isStarted = true;

            const fill    = document.getElementById('vu-fill-' + k);
            const text    = document.getElementById('vu-text-' + k);
            const pct     = document.getElementById('vu-pct-' + k);
            const icon    = document.getElementById('vu-icon-' + k);

            function tick() {{
                if (!analyser) return;
                analyser.getByteTimeDomainData(data);

                let sum = 0;
                for (let i = 0; i < bufLen; i++) {{
                    const v = (data[i] - 128) / 128.0;
                    sum += v * v;
                }}
                const rms = Math.sqrt(sum / bufLen);       // 0..~0.5
                level = Math.min(100, Math.round(rms * 350));

                if (fill) fill.style.width = level + '%';
                if (pct)  pct.textContent = level + '%';

                if (level < 5) {{
                    if (text) text.textContent = 'Silencio';
                    if (icon) icon.textContent = '🎤';
                }} else if (level < 30) {{
                    if (text) text.textContent = 'Bajo';
                    if (icon) icon.textContent = '🔉';
                }} else if (level < 70) {{
                    if (text) text.textContent = 'Medio';
                    if (icon) icon.textContent = '🔊';
                }} else {{
                    if (text) text.textContent = '¡Alto!';
                    if (icon) icon.textContent = '🔴';
                }}

                rafId = requestAnimationFrame(tick);
            }}
            tick();
        }} catch (err) {{
            console.warn('Microphone access denied:', err);
            const text = document.getElementById('vu-text-' + k);
            const icon = document.getElementById('vu-icon-' + k);
            if (text) text.textContent = 'Mic denegado';
            if (icon) icon.textContent = '❌';
        }}
    }}

    // Iniciar al cargar (el iframe ejecuta el script directamente)
    startMic();
}})();
</script>
""",
        height=_COMPONENT_HEIGHT,
    )
