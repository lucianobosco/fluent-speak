"""Cortar en frases y comprobar que lo dicho se pueda pronunciar.

Vive en la caja 4 y no en el banco de pruebas porque las dos cosas son parte
del contrato con la caja 3: se le entregan frases enteras, y tienen que ser
frases que un motor de voz sepa leer.
"""

from __future__ import annotations

import re

# Fin de frase: un punto, interrogación o exclamación seguido de espacio o final.
# El negativo de delante evita cortar en decimales ("2.5") y en iniciales.
_FIN_DE_FRASE = re.compile(r"(?<![0-9A-Z])([.!?…])(?=\s|$)")

# Abreviaturas que llevan punto y no terminan frase
_ABREVIATURAS = ("sr.", "sra.", "dr.", "dra.", "etc.", "vs.", "p.ej.", "ej.")

_MARKDOWN = (
    re.compile(r"```"),  # bloque de código
    re.compile(r"(?m)^\s{0,3}[-*+]\s+"),  # viñeta
    re.compile(r"(?m)^\s{0,3}\d+[.)]\s+"),  # lista numerada
    re.compile(r"(?m)^\s{0,3}#{1,6}\s+"),  # título
    re.compile(r"\*\*[^*\n]+\*\*"),  # negrita
    re.compile(r"`[^`\n]+`"),  # código en línea
    re.compile(r"\[[^\]\n]+\]\([^)\n]+\)"),  # enlace
    re.compile(r"(?m)^\s*\|.*\|\s*$"),  # tabla
)

# Rangos de emoji y símbolos decorativos. No se pronuncian: o se pierden o el
# motor lee su nombre en inglés, y las dos cosas son malas.
_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff⬀-⯿️]")


def split_sentences(text: str) -> list[str]:
    """Parte un texto en frases enteras, sin perder la puntuación."""
    frases: list[str] = []
    resto = text
    while True:
        frase, resto = _primera_frase(resto)
        if frase is None:
            break
        frases.append(frase)
    cola = resto.strip()
    if cola:
        frases.append(cola)
    return frases


def _primera_frase(buffer: str) -> tuple[str | None, str]:
    """Devuelve (frase completa, resto) o (None, buffer) si aún no hay una."""
    for coincidencia in _FIN_DE_FRASE.finditer(buffer):
        corte = coincidencia.end()
        candidata = buffer[:corte].strip()
        if candidata and not candidata.lower().endswith(_ABREVIATURAS):
            return candidata, buffer[corte:]
    return None, buffer


def sentence_buffer():
    """Acumula trozos de un flujo y va soltando frases enteras.

    Se usa así, para poder ir hablando mientras el modelo todavía escribe:

        alimentar = sentence_buffer()
        for trozo in flujo:
            for frase in alimentar(trozo):
                await voz.say(frase)
        for frase in alimentar(None):   # None cierra y suelta lo que quede
            await voz.say(frase)
    """
    pendiente = ""

    def alimentar(trozo: str | None) -> list[str]:
        nonlocal pendiente
        if trozo is None:
            cola = pendiente.strip()
            pendiente = ""
            return [cola] if cola else []

        pendiente += trozo
        sueltas = []
        while True:
            frase, resto = _primera_frase(pendiente)
            if frase is None:
                break
            pendiente = resto
            sueltas.append(frase)
        return sueltas

    return alimentar


def has_markdown(text: str) -> bool:
    """Si trae algo que en voz alta no se puede pronunciar."""
    return any(patron.search(text) for patron in _MARKDOWN)


def has_emoji(text: str) -> bool:
    return bool(_EMOJI.search(text))


def looks_spanish(text: str) -> bool:
    """Heurística barata para cazar respuestas que se fueron al inglés.

    No pretende detectar idioma: solo mira si aparecen palabras funcionales
    inglesas, que es como se manifiesta el fallo real —el modelo empieza en
    castellano y se va— y no las tiene ningún texto castellano normal.
    """
    palabras = set(re.findall(r"[a-záéíóúñü]+", text.lower()))
    if not palabras:
        return True
    inglesas = {"the", "and", "you", "your", "with", "that", "this", "have", "here", "would"}
    castellanas = {"que", "de", "la", "el", "en", "un", "una", "por", "para", "con", "no", "te"}
    return len(palabras & castellanas) >= len(palabras & inglesas)


def is_speakable(text: str, *, max_sentences: int = 3) -> tuple[bool, list[str]]:
    """Comprueba que una respuesta sirva para decirse en voz alta.

    Devuelve si pasa y, si no, por qué. Los motivos se acumulan: una respuesta
    puede fallar por varias cosas a la vez y conviene verlas todas.
    """
    motivos = []
    if not text.strip():
        return False, ["vacía"]
    if has_markdown(text):
        motivos.append("markdown")
    if has_emoji(text):
        motivos.append("emojis")
    if len(split_sentences(text)) > max_sentences:
        motivos.append("demasiado larga")
    if not looks_spanish(text):
        motivos.append("no es castellano")
    return not motivos, motivos
