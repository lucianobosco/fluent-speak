"""Configuración centralizada de logging con loguru.

Además del log a stderr, guarda las últimas líneas en memoria para poder
enseñarlas en la interfaz: cambiar de modelo dispara descargas de varios GB y
sin verlas parece que la app se colgó.
"""

from __future__ import annotations

import sys
from collections import deque

from loguru import logger

# Últimas líneas de log, para el panel de depuración de la UI. Un deque acotado
# porque esto vive en memoria mientras dure el proceso.
_RECIENTES: deque[str] = deque(maxlen=400)


def recent_logs(limit: int = 80, level: str | None = None) -> list[str]:
    """Últimas líneas registradas, de más nueva a más vieja.

    Args:
        limit: Cuántas devolver como mucho.
        level: Si se indica, solo las de ese nivel (p. ej. "WARNING").
    """
    lineas = list(_RECIENTES)
    if level:
        lineas = [ln for ln in lineas if f"| {level:<8}|" in ln or f"| {level} " in ln]
    return lineas[-limit:][::-1]


def _guardar(mensaje) -> None:
    """Sink de loguru que acumula en memoria."""
    _RECIENTES.append(str(mensaje).rstrip())


def get_logger(name: str) -> type[logger]:
    """Devuelve un logger para el módulo dado con formato consistente."""
    return logger.bind(name=name)


def configure_logging(level: str = "DEBUG") -> None:
    """Configura logging centralizado.

    Args:
        level: Nivel de log (DEBUG, INFO, WARNING, ERROR).
    """
    logger.remove()  # Remover handler por defecto
    logger.add(
        _guardar,
        format="{time:HH:mm:ss} | {level: <8}| {name}:{function} - {message}",
        level=level,
    )
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        level=level,
    )


# Configurar logging por defecto al importar
configure_logging()
