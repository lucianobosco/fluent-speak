"""Configuración de la caja 4. Propia, para poder usarla suelta."""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Lo que se le pide al modelo. Está aquí y no en el motor porque no depende de
# quién razone: vale igual para un Qwen local que para la API de Claude.
#
# Cada línea responde a algo que rompe la conversación hablada:
# las viñetas y el markdown no se pueden pronunciar, las respuestas largas
# tapan al que pregunta, y los identificadores en código salen ilegibles por el
# altavoz.
PROMPT_POR_DEFECTO = """\
Sos un compañero de programación y estás hablando por voz, no escribiendo.

Contestá en castellano rioplatense, de vos, en tres frases como mucho.
Nunca uses markdown, viñetas, numeraciones, bloques de código ni emojis:
todo lo que digas se va a pronunciar en voz alta tal cual.
Si tenés que nombrar código, decilo como lo dirías hablando.
Si no entendés algo, preguntá en una frase en vez de inventar.
Lo que te llega viene de un transcriptor y puede traer palabras mal: deducí
por contexto y seguí, no te quedes en el error.\
"""


@dataclass
class BrainConfig:
    """Qué modelo razona, cómo se le habla y cuánto recuerda.

    Attributes:
        engine: "ollama" (local, por HTTP). Preparado para añadir la nube sin
            tocar la caja.
        model: Nombre del modelo en el motor. El de por defecto salió del
            barrido; ver RESULTS.md.
        host: Dónde escucha el motor. La variable OLLAMA_HOST manda sobre esto,
            que es como el contenedor apunta al servicio del compose.
        temperature: Cuánto se aparta de lo más probable.
        max_tokens: Techo de la respuesta. Holgado a propósito aunque se pidan
            tres frases: los modelos que razonan gastan parte del presupuesto
            pensando, y con el techo justo devolverían la respuesta vacía.
        history_turns: Cuántos intercambios recuerda. Se recorta por los más
            viejos; el prompt del sistema no se toca nunca.
        timeout_s: Cuánto esperar al motor antes de darlo por perdido.
        repeat_penalty: Cuánto castiga repetir lo ya dicho. Por encima de 1 se
            aparta de lo que acaba de decir, y es la palanca que rompe el bucle
            de dos modelos parafraseándose entre ellos.
        repeat_last_n: Cuántos tokens atrás mira para aplicar ese castigo.
        think: Pedir explícitamente el modo de razonamiento. Apagado: no se
            puede desactivar desde aquí —los modelos que piensan, piensan— pero
            al menos su monólogo va a un campo aparte y no a la respuesta.
        system_prompt: Qué se le pide. Ver PROMPT_POR_DEFECTO.
    """

    engine: str = "ollama"
    model: str = "llama3.1:8b"
    host: str = "http://ollama:11434"
    temperature: float = 0.6
    max_tokens: int = 400
    history_turns: int = 8
    timeout_s: float = 60.0
    repeat_penalty: float = 1.2
    repeat_last_n: int = 512
    think: bool = False
    system_prompt: str = field(default=PROMPT_POR_DEFECTO)

    def __post_init__(self) -> None:
        # env > fichero > defecto, igual que en las otras cajas
        self.host = os.getenv("OLLAMA_HOST") or self.host

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> BrainConfig:
        """Construye ignorando claves desconocidas, para no romper con TOML viejos."""
        conocidas = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in conocidas})

    @classmethod
    def load(cls, path: str | Path) -> BrainConfig:
        """Lee un TOML con una sección [brain], o su raíz."""
        destino = Path(path)
        if not destino.is_file():
            return cls()
        with destino.open("rb") as fh:
            crudo = tomllib.load(fh)
        return cls.from_dict(crudo.get("brain", crudo))
