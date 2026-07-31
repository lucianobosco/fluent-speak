"""Medidor de nivel de entrada, independiente de la conversación.

El nivel que publica el VAD solo existe mientras hay una sesión escuchando, y
justamente querés ver la barra *antes* de empezar, para comprobar que el
micrófono es el bueno y que el volumen llega.

Esto abre el micrófono aparte y solo mide: no transcribe ni guarda nada. Suelta
el dispositivo en cuanto arranca una sesión de verdad, porque en ALSA directo
dos lectores del mismo `hw:` pueden estorbarse.
"""

from __future__ import annotations

import threading

from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 16000
FRAMES = 480  # 30 ms, igual que el VAD


class LevelMonitor:
    """Lee el micrófono en un hilo y publica el nivel, nada más."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._running = False
        self._level = 0
        self._device_index: int | None = None
        self._gain = 1.0
        self._error: str | None = None

    @property
    def level(self) -> int:
        return self._level

    @property
    def running(self) -> bool:
        return self._running

    @property
    def error(self) -> str | None:
        return self._error

    def start(self, device_index: int | None = None, gain: float = 1.0) -> None:
        """Empieza a medir. Si cambian el dispositivo o la ganancia, reinicia."""
        if self._running:
            if device_index == self._device_index and gain == self._gain:
                return
            self.stop()

        self._device_index = device_index
        self._gain = gain
        self._error = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="fluent-speak-level", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Suelta el micrófono y espera a que muera el hilo."""
        self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
        self._thread = None
        self._level = 0

    def _loop(self) -> None:
        try:
            import pyaudio

            from fluent_speak.infrastructure.vad.webrtc_vad import _formato_nativo, _nivel
            from fluent_speak.shared.audio_utils import apply_gain, to_mono_16k
        except ImportError as exc:
            self._error = f"falta el extra `mic`: {exc}"
            self._running = False
            return

        audio = None
        stream = None
        try:
            audio = pyaudio.PyAudio()
            if self._device_index is None:
                info = audio.get_default_input_device_info()
            else:
                info = audio.get_device_info_by_index(self._device_index)

            # Abrir a lo que el dispositivo dé y convertir, como hace el VAD
            src_rate, src_channels = _formato_nativo(info)
            src_frames = int(FRAMES * src_rate / SAMPLE_RATE)

            stream = audio.open(
                format=pyaudio.paInt16,
                channels=src_channels,
                rate=src_rate,
                input=True,
                frames_per_buffer=src_frames,
                input_device_index=int(info["index"]),
            )
            while self._running:
                chunk = stream.read(src_frames, exception_on_overflow=False)
                chunk = to_mono_16k(chunk, src_rate, src_channels)
                self._level = _nivel(apply_gain(chunk, self._gain))
        except Exception as exc:  # noqa: BLE001 - hay que enseñarlo, no morir
            self._error = str(exc)
            logger.debug(f"Medidor de nivel detenido: {exc}")
        finally:
            self._running = False
            self._level = 0
            if stream is not None:
                stream.stop_stream()
                stream.close()
            if audio is not None:
                audio.terminate()


_monitor = LevelMonitor()


def get_level_monitor() -> LevelMonitor:
    """Devuelve el medidor del proceso; el micrófono es uno solo."""
    return _monitor
