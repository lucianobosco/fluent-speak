"""Motores de razonamiento, cada uno detrás del mismo protocolo.

Hoy hay uno solo, Ollama por HTTP. El protocolo existe igual porque es lo que
permite doblarlo en los tests —que corren sin GPU y sin red— y porque añadir la
nube después es escribir otra clase, no tocar la caja.

Todos entregan la respuesta en trozos. No es un lujo: la caja 3 puede empezar a
hablar en cuanto hay una frase completa, así que esperar a la respuesta entera
duplicaría la espera que se nota.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from typing import Any, Protocol

from fluent_speak.brain.config import BrainConfig
from fluent_speak.brain.models import Message


class Engine(Protocol):
    """Lo mínimo que tiene que saber hacer un motor de razonamiento."""

    name: str

    def stream(self, messages: list[Message]) -> Iterator[str]:
        """Va soltando la respuesta en trozos, según la genera."""
        ...

    def load(self) -> None:
        """Deja el motor listo. Separado para poder pagar el coste cuando uno quiera."""
        ...

    def list_models(self) -> list[str]:
        """Qué modelos hay. Lista vacía si el motor no responde, nunca excepción."""
        ...


class OllamaEngine(Engine):
    """Ollama por HTTP.

    El modelo vive en otro contenedor y sigue cargado entre llamadas, que es
    justo lo que hace falta: cargar uno de 8B cuesta segundos y pagarlo en cada
    turno haría la conversación inservible.
    """

    name = "ollama"

    def __init__(self, config: BrainConfig | None = None) -> None:
        self._config = config or BrainConfig()
        self._cliente: Any = None

    def _get_client(self) -> Any:
        if self._cliente is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - httpx es dependencia del núcleo
                raise RuntimeError(
                    "httpx es necesario para hablar con Ollama. Instalalo con: pip install httpx"
                ) from exc
            self._cliente = httpx.Client(
                base_url=self._config.host.rstrip("/"),
                timeout=self._config.timeout_s,
            )
        return self._cliente

    def load(self) -> None:
        """Carga el modelo en la GPU sin generar nada, para no pagarlo en el primer turno."""
        cliente = self._get_client()
        respuesta = cliente.post(
            "/api/generate",
            json={"model": self._config.model, "prompt": "", "stream": False},
        )
        respuesta.raise_for_status()

    def stream(self, messages: list[Message]) -> Iterator[str]:
        cliente = self._get_client()
        cuerpo = {
            "model": self._config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "temperature": self._config.temperature,
                "num_predict": self._config.max_tokens,
                "repeat_penalty": self._config.repeat_penalty,
                "repeat_last_n": self._config.repeat_last_n,
            },
        }
        # "think": false NO apaga el razonamiento en Ollama 0.32: lo que hace es
        # dejar de separarlo, y entonces el modelo vuelca su monólogo interno
        # dentro de la respuesta. Omitiendo el campo, Ollama lo manda a
        # `message.thinking`, que aquí se ignora, y `content` queda limpio.
        # Eso sí: el contenido no empieza a salir hasta que el modelo terminó de
        # pensar, y ese retraso cuenta, que es exactamente lo que hay que medir.
        if self._config.think:
            cuerpo["think"] = True
        with cliente.stream("POST", "/api/chat", json=cuerpo) as respuesta:
            respuesta.raise_for_status()
            for linea in respuesta.iter_lines():
                if not linea:
                    continue
                trozo = json.loads(linea)
                if trozo.get("error"):
                    raise RuntimeError(f"Ollama: {trozo['error']}")
                # Solo `content`: el razonamiento va en `thinking` y no se dice
                contenido = trozo.get("message", {}).get("content", "")
                if contenido:
                    yield contenido
                if trozo.get("done"):
                    break

    def list_models(self) -> list[str]:
        """Qué modelos tiene descargados. Vacío si no contesta: no es un error fatal."""
        try:
            respuesta = self._get_client().get("/api/tags")
            respuesta.raise_for_status()
            return sorted(m["name"] for m in respuesta.json().get("models", []))
        except Exception:  # noqa: BLE001 - preguntar qué hay no debería tumbar nada
            return []

    def vram_mb(self) -> int:
        """Cuánta VRAM ocupa **este** modelo.

        Filtrando por nombre, no sumando lo que haya: Ollama deja los modelos
        cargados unos minutos después de usarlos, así que en un barrido conviven
        varios y el total no diría nada de ninguno.
        """
        try:
            respuesta = self._get_client().get("/api/ps")
            respuesta.raise_for_status()
            # Ollama devuelve el nombre con la etiqueta puesta ("phi4-mini:latest")
            # aunque se haya pedido sin ella, así que se comparan normalizados
            buscado = _sin_latest(self._config.model)
            for cargado in respuesta.json().get("models", []):
                nombres = {
                    _sin_latest(cargado.get("name", "")),
                    _sin_latest(cargado.get("model", "")),
                }
                if buscado in nombres:
                    return cargado.get("size_vram", 0) // (1024 * 1024)
            return 0
        except Exception:  # noqa: BLE001 - la VRAM es informativa, no crítica
            return 0

    def unload(self) -> None:
        """Saca el modelo de la GPU. Entre medidas, para que no se pisen."""
        with contextlib.suppress(Exception):
            self._get_client().post(
                "/api/generate",
                json={"model": self._config.model, "keep_alive": 0},
            )


def _sin_latest(nombre: str) -> str:
    return nombre[: -len(":latest")] if nombre.endswith(":latest") else nombre


MOTORES: dict[str, type[Engine]] = {
    "ollama": OllamaEngine,
}


def build(config: BrainConfig) -> Engine:
    """Devuelve el motor que pida la configuración."""
    clase = MOTORES.get(config.engine)
    if clase is None:
        raise ValueError(
            f"Motor de razonamiento desconocido: {config.engine!r}. Hay: {list(MOTORES)}"
        )
    return clase(config)
