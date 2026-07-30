"""WebRTC VAD adapter para detección de actividad de voz.

Implementa VoiceActivityDetector usando webrtcvad y pyaudio para
captura de micrófono en tiempo real. Detecta inicio/fin de habla
para disparar el envío de mensajes al LLM.

Flujo:
    [Hablas] → VAD detecta inicio → [Silencio] → VAD detecta fin
              → callback on_speech_start    → callback on_speech_end

El audio capturado se envía al STT adapter para transcripción.
"""

import io
import logging
import threading
import time
from collections import deque
from typing import Callable, Optional

import numpy as np
import webrtcvad
try:
    import pyaudio
except ImportError:
    # Instalación: pip install PyAudio
    # En Linux: apt-get install portaudio19-dev
    pyaudio = None

from fluent_speak.domain.port.vad_port import VoiceActivityDetector


logger = logging.getLogger(__name__)


class WebRTCVAD(VoiceActivityDetector):
    """Detector de actividad de voz basado en WebRTC + micrófono.

    Configura umbral de sensibilidad (0-3, más alto = menos sensible) y
    detecta cuándo el usuario empieza y termina de hablar usando análisis
    de energía del audio en tiempo real.

    Args:
        sensitivity: Umbral de sensibilidad (0=muy sensible, 3=poco sensible).
            Default: 2 (balanceado para habla normal)
        sample_rate: Tasa de muestreo del audio (Hz). Default: 16000
        chunk_duration_ms: Duración del chunk en ms. Default: 30ms

    Usage:
        vad = WebRTCVAD(sensitivity=2)
        await vad.listen(
            on_speech_start=lambda: print("¡Habla detectada!"),
            on_speech_end=lambda: print("Silencio detectado"),
        )
    """

    def __init__(
        self,
        sensitivity: int = 2,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 30,
    ) -> None:
        if sensitivity not in (0, 1, 2, 3):
            raise ValueError("sensitivity debe estar entre 0 y 3")

        self._sensitivity = sensitivity
        self._sample_rate = sample_rate
        self._chunk_duration_ms = chunk_duration_ms
        self._vad = webrtcvad.Vad()
        self._vad.set_mode(sensitivity)

        # Control de estado
        self._is_listening: bool = False
        self._audio_stream: Optional[pyaudio.PyAudio] = None  # type: ignore[misc]
        self._audio_thread: Optional[threading.Thread] = None

        # Buffer de audio capturado durante el speech
        self._audio_buffer: deque[bytes] = deque()
        self._buffer_lock = threading.Lock()

        # Calcular bytes por chunk (16kHz, 16-bit mono)
        self._bytes_per_chunk = int(
            self._sample_rate * self._chunk_duration_ms / 1000 * 2
        )

    @property
    def is_listening(self) -> bool:
        """Indica si el VAD está activo escuchando el micrófono."""
        return self._is_listening

    @property
    def captured_audio_bytes(self) -> bytes:
        """Devuelve todo el audio capturado durante la última detección de habla."""
        with self._buffer_lock:
            return b"".join(self._audio_buffer)

    def clear_buffer(self) -> None:
        """Limpia el buffer de audio capturado."""
        with self._buffer_lock:
            self._audio_buffer.clear()

    async def listen(
        self,
        on_speech_start: Callable[[], None],
        on_speech_end: Callable[[], None],
        on_audio_chunk: Optional[Callable[[bytes], None]] = None,
        silence_threshold_seconds: float = 1.5,
    ) -> None:
        """Escucha el micrófono y notifica eventos de voz.

        Este método ES bloqueante hasta que se llama stop(). Para detenerlo,
        llamar desde otro hilo: vad.stop() o usar Ctrl+C.

        Args:
            on_speech_start: Callback cuando se detecta inicio de habla.
            on_speech_end: Callback cuando se detecta fin de habla (silencio).
            on_audio_chunk: Callback opcional para procesar chunks de audio en tiempo real.
            silence_threshold_seconds: Segundos de silencio antes de disparar on_speech_end.
        """
        if pyaudio is None:
            raise RuntimeError(
                "PyAudio no está instalado. Instálalo con: pip install PyAudio\n"
                "En Linux: sudo apt-get install portaudio19-dev && pip install PyAudio"
            )

        self._is_listening = True
        self._silence_threshold_samples = int(silence_threshold_seconds * 1000 / self._chunk_duration_ms)

        try:
            self._audio_stream = pyaudio.PyAudio()  # type: ignore[assignment]

            # Obtener dispositivo de entrada por defecto
            default_device = self._audio_stream.get_default_input_device_info()  # type: ignore[union-attr]
            logger.info(f"VAD usando micrófono: {default_device.get('name')}")

            # Abrir stream de audio
            stream = self._audio_stream.open(  # type: ignore[union-attr]
                format=pyaudio.paInt16,  # 16-bit
                channels=1,  # mono
                rate=self._sample_rate,
                input=True,
                frames_per_buffer=self._chunk_duration_ms * self._sample_rate // 1000,
                input_device_index=int(default_device.get("index")),
            )

            logger.info(
                f"VAD activo. Sensibilidad: {self._sensitivity}. "
                f"Umbral silencio: {silence_threshold_seconds}s"
            )

            # Variables de estado del speech
            speech_detected = False
            silence_counter = 0

            while self._is_listening:
                try:
                    chunk = stream.read(self._bytes_per_chunk, exception_on_overflow=False)
                except OSError as e:
                    logger.error(f"Error leyendo audio: {e}")
                    break

                # Verificar si es voz con WebRTC VAD
                is_voice = self._vad.is_speech(chunk, self._sample_rate)

                if is_voice:
                    if not speech_detected:
                        # ¡Inicio de habla detectado!
                        speech_detected = True
                        silence_counter = 0
                        logger.info("🎙️ Inicio de habla detectado")
                        on_speech_start()
                        with self._buffer_lock:
                            self._audio_buffer.clear()

                    # Guardar audio en buffer
                    with self._buffer_lock:
                        self._audio_buffer.append(chunk)

                    silence_counter = 0
                else:
                    # No es voz — es silencio o ruido de fondo
                    if speech_detected and on_audio_chunk:
                        # Enviar chunk al callback para procesamiento incremental
                        on_audio_chunk(chunk)

                    silence_counter += 1

                    if silence_counter >= self._silence_threshold_samples:
                        # ¡Silencio sostenido! Fin de habla
                        logger.info("🔇 Fin de habla detectado (silencio)")
                        on_speech_end()

                        speech_detected = False
                        silence_counter = 0

            stream.close()

        except KeyboardInterrupt:
            logger.info("VAD detenido por el usuario (Ctrl+C)")
        finally:
            self._is_listening = False
            if self._audio_stream:
                self._audio_stream.close()  # type: ignore[union-attr]
                self._audio_stream = None

    def stop(self) -> None:
        """Detiene el VAD de manera limpia."""
        self._is_listening = False
        logger.info("VAD stop solicitado")

    def __enter__(self):
        """Soporte para contexto (with vad:)."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Limpia recursos al salir del contexto."""
        self.stop()