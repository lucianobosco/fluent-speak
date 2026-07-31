"""Tasa de error de palabras (WER): cuánto se desvía una transcripción del texto real.

WER = (sustituciones + inserciones + borrados) / palabras de referencia

Se normaliza antes de comparar, porque a nadie le importa que el modelo escriba
"¿qué?" y la referencia "que": mayúsculas, tildes y puntuación no son errores de
transcripción para nuestro caso.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Puntuación y signos que no cuentan como error
_PUNTUACION = re.compile(r"[^\w\s]", re.UNICODE)
_ESPACIOS = re.compile(r"\s+")


def normalize(texto: str, *, strip_accents: bool = True) -> str:
    """Deja el texto comparable: minúsculas, sin puntuación y sin espacios de más.

    Args:
        texto: El texto a normalizar.
        strip_accents: Quitar tildes. Whisper a veces acentúa distinto y eso no
            debería contar como error de transcripción.
    """
    texto = texto.lower().strip()
    if strip_accents:
        texto = "".join(
            c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
        )
    texto = _PUNTUACION.sub(" ", texto)
    return _ESPACIOS.sub(" ", texto).strip()


@dataclass(frozen=True)
class WerResult:
    """Desglose del error, no solo el número final."""

    wer: float
    substitutions: int
    insertions: int
    deletions: int
    reference_words: int

    @property
    def hits(self) -> int:
        return self.reference_words - self.substitutions - self.deletions

    @property
    def percent(self) -> float:
        return self.wer * 100


def word_error_rate(reference: str, hypothesis: str, *, strip_accents: bool = True) -> WerResult:
    """Compara dos textos y devuelve el desglose del error.

    Con referencia vacía: 0 si la hipótesis también lo está, 1 si inventó algo.
    """
    ref = normalize(reference, strip_accents=strip_accents).split()
    hip = normalize(hypothesis, strip_accents=strip_accents).split()

    if not ref:
        return WerResult(0.0 if not hip else 1.0, 0, len(hip), 0, 0)

    # Levenshtein a nivel de palabra, quedándose solo con dos filas: la matriz
    # completa no hace falta y con frases largas ocuparía de más.
    anterior = list(range(len(hip) + 1))
    ops_ant = [(0, i, 0) for i in range(len(hip) + 1)]  # (sust, ins, borr)

    for i, palabra_ref in enumerate(ref, start=1):
        actual = [i]
        ops_act = [(0, 0, i)]
        for j, palabra_hip in enumerate(hip, start=1):
            if palabra_ref == palabra_hip:
                coste, ops = anterior[j - 1], ops_ant[j - 1]
            else:
                candidatos = (
                    (anterior[j - 1] + 1, _mas(ops_ant[j - 1], sust=1)),  # sustituir
                    (actual[j - 1] + 1, _mas(ops_act[j - 1], ins=1)),  # insertar
                    (anterior[j] + 1, _mas(ops_ant[j], borr=1)),  # borrar
                )
                coste, ops = min(candidatos, key=lambda c: c[0])
            actual.append(coste)
            ops_act.append(ops)
        anterior, ops_ant = actual, ops_act

    sust, ins, borr = ops_ant[-1]
    return WerResult((sust + ins + borr) / len(ref), sust, ins, borr, len(ref))


def _mas(ops: tuple[int, int, int], *, sust: int = 0, ins: int = 0, borr: int = 0):
    return (ops[0] + sust, ops[1] + ins, ops[2] + borr)
