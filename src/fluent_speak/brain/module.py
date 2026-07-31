"""La caja 4: recibe texto, devuelve texto.

Es la única de las tres con estado: se acuerda de lo que se dijo antes. Ese
historial es suyo y no se comparte, que es lo que permite tener dos cerebros
distintos hablando entre sí sobre el mismo motor.

No sabe nada de audio. Lo que le llega ya es texto y lo que devuelve lo dirá
otro.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from fluent_speak.brain.config import BrainConfig
from fluent_speak.brain.diagnostics import Attempt, Diagnostics
from fluent_speak.brain.engines import Engine, build
from fluent_speak.brain.models import Message, Reply
from fluent_speak.brain.text import sentence_buffer, split_sentences

_FIN = object()  # centinela para cerrar la cola del productor


class Brain:
    """Texto a texto, con memoria.

    Uso:
        cerebro = Brain(BrainConfig(model="qwen3:4b"))
        respuesta = await cerebro.think("¿me escuchás?")

        # o, para ir hablando mientras todavía escribe:
        async for frase in cerebro.think_aloud("contame algo"):
            await voz.say(frase)
    """

    def __init__(self, config: BrainConfig | None = None, engine: Engine | None = None) -> None:
        self.config = config or BrainConfig()
        self._engine = engine or build(self.config)
        self.diagnostics = Diagnostics()
        self.history: list[Message] = []

    async def think(self, text: str) -> Reply:
        """Contesta a un turno, entero.

        Con texto vacío devuelve respuesta vacía en vez de fallar: es lo
        razonable cuando el transcriptor no entendió nada.
        """
        if not text.strip():
            return Reply(text="")

        mensajes = self._compose(text)
        try:
            respuesta = await asyncio.to_thread(self._collect, mensajes)
        except Exception as exc:
            self.diagnostics.record(Attempt(len(text), 0, 0.0, 0.0, error=str(exc)))
            raise

        self._remember(text, respuesta.text)
        self.diagnostics.record(
            Attempt(
                len(text),
                len(respuesta.text),
                respuesta.first_sentence_s,
                respuesta.elapsed_s,
                respuesta.tokens,
            )
        )
        return respuesta

    async def think_aloud(self, text: str) -> AsyncIterator[str]:
        """Va soltando frases enteras según las escribe, para poder ir hablando.

        Es la forma que importa en una conversación: la primera frase sale
        mucho antes que la última, y la caja 3 puede empezar con ella.
        """
        if not text.strip():
            return

        mensajes = self._compose(text)
        cola: asyncio.Queue = asyncio.Queue()
        bucle = asyncio.get_running_loop()
        inicio = time.monotonic()

        def producir() -> None:
            alimentar = sentence_buffer()
            try:
                for trozo in self._engine.stream(mensajes):
                    for frase in alimentar(trozo):
                        bucle.call_soon_threadsafe(cola.put_nowait, frase)
                for frase in alimentar(None):
                    bucle.call_soon_threadsafe(cola.put_nowait, frase)
            except Exception as exc:  # noqa: BLE001 - viaja por la cola y se relanza fuera
                bucle.call_soon_threadsafe(cola.put_nowait, exc)
            finally:
                bucle.call_soon_threadsafe(cola.put_nowait, _FIN)

        tarea = asyncio.create_task(asyncio.to_thread(producir))
        dichas: list[str] = []
        primera = 0.0
        try:
            while True:
                elemento = await cola.get()
                if elemento is _FIN:
                    break
                if isinstance(elemento, Exception):
                    self.diagnostics.record(Attempt(len(text), 0, 0.0, 0.0, error=str(elemento)))
                    raise elemento
                if not dichas:
                    primera = time.monotonic() - inicio
                dichas.append(elemento)
                yield elemento
        finally:
            await tarea

        completa = " ".join(dichas)
        self._remember(text, completa)
        self.diagnostics.record(
            Attempt(len(text), len(completa), primera, time.monotonic() - inicio)
        )

    def _collect(self, mensajes: list[Message]) -> Reply:
        """Consume el flujo entero midiendo los dos tiempos que importan."""
        inicio = time.monotonic()
        primer_token = 0.0
        primera_frase = 0.0
        trozos: list[str] = []
        alimentar = sentence_buffer()

        for trozo in self._engine.stream(mensajes):
            if not trozos:
                primer_token = time.monotonic() - inicio
            trozos.append(trozo)
            if not primera_frase and alimentar(trozo):
                primera_frase = time.monotonic() - inicio

        texto = "".join(trozos).strip()
        transcurrido = time.monotonic() - inicio
        # Si no llegó a cerrar ninguna frase, la respuesta entera es la frase
        if not primera_frase:
            primera_frase = transcurrido

        return Reply(
            text=texto,
            first_token_s=primer_token,
            first_sentence_s=primera_frase,
            elapsed_s=transcurrido,
            tokens=_tokens_aproximados(texto),
        )

    def _compose(self, text: str) -> list[Message]:
        """El prompt del sistema, lo que se recuerda y el turno nuevo."""
        return [
            Message("system", self.config.system_prompt),
            *self.history,
            Message("user", text),
        ]

    def _remember(self, pregunta: str, respuesta: str) -> None:
        """Guarda el turno y recorta por los más viejos.

        El prompt del sistema no está en el historial, así que recortar no puede
        hacer que el modelo se olvide de cómo tiene que contestar.
        """
        self.history.append(Message("user", pregunta))
        self.history.append(Message("assistant", respuesta))
        de_mas = len(self.history) - self.config.history_turns * 2
        if de_mas > 0:
            del self.history[:de_mas]

    def forget(self) -> None:
        """Empieza una conversación nueva sin tocar la configuración."""
        self.history.clear()

    def warm_up(self) -> None:
        """Carga el modelo ahora, para que el primer turno no lo pague."""
        self._engine.load()

    @property
    def engine_name(self) -> str:
        return self._engine.name


def _tokens_aproximados(texto: str) -> int:
    """Cuenta de tokens a ojo, para no depender de que el motor la dé.

    Sirve para comparar modelos entre sí, que es lo único que se le pide.
    """
    return len(split_sentences(texto)) + len(texto.split())
