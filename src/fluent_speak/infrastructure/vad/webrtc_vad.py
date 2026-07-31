"""WebRTC VAD adapter para detección de actividad de voz.

Implementa VoiceActivityDetector usando webrtcvad y pyaudio para
captura de micrófono en tiempo real. Detecta inicio/fin de habla
para disparar el envío de mensajes al LLM.

Flujo:
    [Hablas] → VAD detecta inicio → [Silencio] → VAD detecta fin
              → callback on_speech_start    → callback on_speech_end

El audio capturado se envía al STT adapter para transcripción.
"""

import threading
from collections import deque
from collections.abc import Callable
from typing import Any

try:
    import pyaudio
except ImportError:
    # Instalación: pip install PyAudio
    # En Linux: apt-get install portaudio19-dev
    pyaudio = None

from fluent_speak.domain.port.vad_port import VoiceActivityDetector
from fluent_speak.shared.audio_utils import apply_gain, to_mono_16k
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

SAMPLE_RATE_OBJETIVO = 16000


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
        input_gain: Multiplicador de volumen del micrófono. Default: 1.0 (sin tocar)
        device_index: Índice del micrófono. None = el predeterminado del sistema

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
        input_gain: float = 1.0,
        device_index: int | None = None,
    ) -> None:
        if sensitivity not in (0, 1, 2, 3):
            raise ValueError("sensitivity debe estar entre 0 y 3")
        if chunk_duration_ms not in (10, 20, 30):
            raise ValueError("chunk_duration_ms debe ser 10, 20 o 30 (limitación de WebRTC VAD)")

        self._sensitivity = sensitivity
        self._sample_rate = sample_rate
        self._chunk_duration_ms = chunk_duration_ms
        self._input_gain = input_gain
        self._device_index = device_index
        self._input_level = 0  # 0-100, el último nivel medido
        self._vad: Any = None  # se crea perezosamente: webrtcvad es una extensión C

        # Control de estado
        self._is_listening: bool = False
        self._audio_stream: Any | None = None
        self._audio_thread: threading.Thread | None = None

        # Buffer de audio capturado durante el speech
        self._audio_buffer: deque[bytes] = deque()
        self._buffer_lock = threading.Lock()

        # WebRTC VAD trabaja con frames de 10/20/30ms; pyaudio lee frames, no bytes
        self._frames_per_chunk = int(self._sample_rate * self._chunk_duration_ms / 1000)
        self._bytes_per_chunk = self._frames_per_chunk * 2  # 16-bit mono

    @property
    def input_level(self) -> int:
        """Nivel de entrada del último chunk, de 0 a 100, ya con la ganancia.

        Es lo que oye de verdad el detector, no lo que capta el navegador.
        """
        return self._input_level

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

    def _get_vad(self) -> Any:
        """Inicializa el motor WebRTC VAD la primera vez que se usa."""
        if self._vad is None:
            try:
                import webrtcvad
            except ImportError as exc:
                raise RuntimeError(
                    "webrtcvad no está instalado. Instálalo con: pip install webrtcvad"
                ) from exc
            self._vad = webrtcvad.Vad(self._sensitivity)
        return self._vad

    async def listen(
        self,
        on_speech_start: Callable[[], None],
        on_speech_end: Callable[[], None],
        on_audio_chunk: Callable[[bytes], None] | None = None,
        silence_threshold_seconds: float = 1.5,
    ) -> None:
        """Escucha el micrófono y notifica eventos de voz.

        La captura corre en un hilo aparte para no bloquear el event loop, pero
        la corrutina no retorna hasta que se llama a `stop()`. Los callbacks se
        invocan **desde ese hilo**, así que deben ser rápidos y thread-safe.

        Args:
            on_speech_start: Callback cuando se detecta inicio de habla.
            on_speech_end: Callback cuando se detecta fin de habla (silencio).
            on_audio_chunk: Callback opcional para procesar chunks de audio en tiempo real.
            silence_threshold_seconds: Segundos de silencio antes de disparar on_speech_end.
        """
        import asyncio

        await asyncio.to_thread(
            self._capture_loop,
            on_speech_start,
            on_speech_end,
            on_audio_chunk,
            silence_threshold_seconds,
        )

    def _capture_loop(
        self,
        on_speech_start: Callable[[], None],
        on_speech_end: Callable[[], None],
        on_audio_chunk: Callable[[bytes], None] | None = None,
        silence_threshold_seconds: float = 1.5,
    ) -> None:
        """Bucle de captura síncrono (ver `listen`)."""
        if pyaudio is None:
            raise RuntimeError(
                "PyAudio no está instalado. Instálalo con: pip install PyAudio\n"
                "En Linux: sudo apt-get install portaudio19-dev && pip install PyAudio"
            )

        vad = self._get_vad()
        self._is_listening = True
        silence_threshold_chunks = int(silence_threshold_seconds * 1000 / self._chunk_duration_ms)

        stream = None
        try:
            self._audio_stream = pyaudio.PyAudio()  # type: ignore[assignment]

            # Dispositivo elegido, o el predeterminado del sistema si no se indicó
            if self._device_index is None:
                device = self._audio_stream.get_default_input_device_info()  # type: ignore[union-attr]
            else:
                device = self._audio_stream.get_device_info_by_index(  # type: ignore[union-attr]
                    self._device_index
                )
            # Cada dispositivo abre a lo suyo: el micrófono interno de un
            # portátil suele ser estéreo a 44,1 o 48 kHz, y pedirle 16 kHz mono
            # falla con "Invalid sample rate". Se abre a lo que dé y se convierte.
            src_rate, src_channels = _formato_nativo(device)
            src_frames = int(self._frames_per_chunk * src_rate / self._sample_rate)
            logger.info(
                f"VAD usando micrófono: [{device.get('index')}] {device.get('name')} "
                f"({src_rate} Hz, {src_channels} canal(es))"
            )

            stream = self._audio_stream.open(  # type: ignore[union-attr]
                format=pyaudio.paInt16,
                channels=src_channels,
                rate=src_rate,
                input=True,
                frames_per_buffer=src_frames,
                input_device_index=int(device.get("index")),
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
                    # pyaudio.read() cuenta frames, no bytes
                    chunk = stream.read(src_frames, exception_on_overflow=False)
                except OSError as e:
                    logger.error(f"Error leyendo audio: {e}")
                    break

                chunk = to_mono_16k(chunk, src_rate, src_channels)

                if len(chunk) != self._bytes_per_chunk:
                    # WebRTC VAD exige el frame exacto; un chunk corto es fin de stream
                    continue

                # La ganancia va antes de detectar: con un micrófono bajo, el VAD
                # no llegaría a considerarlo voz y no se dispararía ningún turno.
                chunk = apply_gain(chunk, self._input_gain)
                self._input_level = _nivel(chunk)

                # Verificar si es voz con WebRTC VAD
                is_voice = vad.is_speech(chunk, self._sample_rate)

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
                    if on_audio_chunk:
                        on_audio_chunk(chunk)

                    silence_counter = 0
                else:
                    # No es voz — es silencio o ruido de fondo
                    if speech_detected:
                        # Las pausas entre palabras forman parte de la frase: se
                        # guardan igual para no cortar el audio que irá al STT.
                        with self._buffer_lock:
                            self._audio_buffer.append(chunk)
                        if on_audio_chunk:
                            on_audio_chunk(chunk)

                    silence_counter += 1

                    if speech_detected and silence_counter >= silence_threshold_chunks:
                        # ¡Silencio sostenido! Fin de habla
                        logger.info("🔇 Fin de habla detectado (silencio)")
                        on_speech_end()

                        speech_detected = False
                        silence_counter = 0

        except KeyboardInterrupt:
            logger.info("VAD detenido por el usuario (Ctrl+C)")
        finally:
            self._is_listening = False
            if stream is not None:
                stream.stop_stream()
                stream.close()
            if self._audio_stream:
                self._audio_stream.terminate()  # type: ignore[union-attr]
                self._audio_stream = None

    @staticmethod
    def list_available_microphones() -> list[dict[str, Any]]:
        """Lista los dispositivos de entrada disponibles (índice y nombre)."""
        if pyaudio is None:
            raise RuntimeError(
                "PyAudio no está instalado. Instálalo con: pip install PyAudio\n"
                "En Linux: sudo apt-get install portaudio19-dev && pip install PyAudio"
            )

        audio = pyaudio.PyAudio()
        try:
            devices: list[dict[str, Any]] = []
            for index in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(index)
                if int(info.get("maxInputChannels", 0)) > 0:
                    devices.append(
                        {
                            "index": index,
                            "name": info.get("name", ""),
                            "sample_rate": int(info.get("defaultSampleRate", 0)),
                        }
                    )
            return devices
        finally:
            audio.terminate()

    def stop(self) -> None:
        """Detiene el VAD de manera limpia."""
        self._input_level = 0
        self._is_listening = False
        logger.info("VAD stop solicitado")

    def __enter__(self):
        """Soporte para contexto (with vad:)."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Limpia recursos al salir del contexto."""
        self.stop()


# Suelo del vúmetro en dBFS: por debajo de esto se considera silencio
_RANGO_DB = 60.0


def _nivel(chunk: bytes) -> int:
    """Nivel de un chunk PCM en una escala 0-100, cómoda para una barra.

    En decibelios y no lineal: la voz vive entre -40 y -10 dBFS, y en escala
    lineal todo eso se aplasta contra el cero. Se mapea el rango [-60, 0] dBFS
    a [0, 100], que es lo que hace cualquier vúmetro.
    """
    import numpy as np

    if not chunk:
        return 0
    muestras = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(muestras**2)))
    if rms <= 0:
        return 0

    dbfs = 20 * np.log10(rms)
    return int(max(0.0, min(100.0, (dbfs + _RANGO_DB) / _RANGO_DB * 100)))


def _formato_nativo(device: dict) -> tuple[int, int]:
    """Frecuencia y canales con los que el dispositivo sí se deja abrir.

    Hay capturadoras que solo aceptan exactamente sus canales: pedir 2 a una de
    4 falla con "Invalid number of channels". Se pide lo que declara.
    """
    rate = int(device.get("defaultSampleRate") or SAMPLE_RATE_OBJETIVO)
    canales = max(1, int(device.get("maxInputChannels") or 1))
    return rate, canales
