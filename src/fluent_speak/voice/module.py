"""La caja 3: recibe texto, devuelve audio.

Sin hardware —no reproduce, solo genera— y sin estado más allá de los contadores
de diagnóstico. Reproducir es cosa de quien la use.
"""

from __future__ import annotations

import asyncio

from fluent_speak.voice.config import VoiceConfig
from fluent_speak.voice.diagnostics import Attempt, Diagnostics
from fluent_speak.voice.engines import Engine, build
from fluent_speak.voice.models import Speech


class Voice:
    """Texto a audio.

    Uso:
        v = Voice(VoiceConfig(engine="piper", voice="data/voces/daniela.onnx"))
        habla = await v.say("Hola, ¿cómo va?")
        open("salida.wav", "wb").write(habla.audio)
    """

    def __init__(self, config: VoiceConfig | None = None, engine: Engine | None = None) -> None:
        self.config = config or VoiceConfig()
        self._engine = engine or build(self.config)
        self.diagnostics = Diagnostics()

    async def say(self, text: str) -> Speech:
        """Sintetiza un texto.

        Con texto vacío devuelve audio vacío en vez de fallar: es lo razonable
        cuando el modelo que razona no contesta nada.
        """
        if not text.strip():
            return Speech(audio=b"", format="wav")

        try:
            habla = await asyncio.to_thread(self._engine.synthesize, text)
        except Exception as exc:
            self.diagnostics.record(Attempt(len(text), 0.0, 0.0, 0.0, error=str(exc)))
            raise

        self.diagnostics.record(
            Attempt(len(text), habla.duration_s, habla.first_chunk_s, habla.elapsed_s)
        )
        return habla

    def warm_up(self) -> None:
        """Carga el motor ahora, para que la primera frase no lo pague."""
        self._engine.load()

    @property
    def engine_name(self) -> str:
        return self._engine.name
