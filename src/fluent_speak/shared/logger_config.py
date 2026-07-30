"""Configuración centralizada de logging con loguru."""

from __future__ import annotations

import sys

from loguru import logger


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
