"""Verificación de locutor con un ResNet34 de VoxCeleb en ONNX.

Convierte el audio en un vector de 256 dimensiones y lo compara por coseno con
el vector de referencia del enrolamiento. Nunca se guarda audio: en disco solo
queda el vector, del que no se puede reconstruir la voz.

El algoritmo (fbank de 80 bandas con normalización de media, coseno contra la
referencia y umbral que se afloja en frases cortas) viene del sistema de dictado
anterior, donde estuvo semanas en uso.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from fluent_speak.domain.port.speaker_port import SpeakerMatch, SpeakerVerifier

SAMPLE_RATE = 16000

# Por debajo de esto el embedding no es fiable y no se juzga
MIN_SECONDS = 1.2

# Con poco audio el embedding es ruidoso, así que se pide menos parecido.
# Una frase de 2 s puede bajar de 0,6 a 0,3 siendo exactamente la misma voz.
SHORT_UTTERANCE_SECONDS = 2.5
SHORT_UTTERANCE_FACTOR = 0.55


class ResNetSpeakerConfig:
    """Configuración del verificador.

    Attributes:
        model_path: ResNet34 de VoxCeleb en ONNX.
        reference_path: .npy con el embedding de la voz enrolada.
        threshold: Coseno mínimo para dar la voz por buena.
    """

    def __init__(
        self,
        model_path: str = "",
        reference_path: str = "",
        threshold: float = 0.50,
    ) -> None:
        self.model_path = model_path
        self.reference_path = reference_path
        self.threshold = threshold


class ResNetSpeakerVerifier(SpeakerVerifier):
    """Verificador de locutor que implementa el port SpeakerVerifier.

    **Falla abierto**: si falta el modelo, falta la referencia o el audio es
    demasiado corto, acepta. Rechazar al propio usuario arruina la conversación;
    colar una frase de más solo molesta.
    """

    NAME = "resnet34-voxceleb"

    def __init__(self, config: ResNetSpeakerConfig | None = None) -> None:
        self._config = config or ResNetSpeakerConfig()
        self._session: Any = None
        self._reference: Any = None
        self._loaded = False

    # -- public SpeakerVerifier methods --------------------------------------

    async def verify(self, audio_data: bytes, sample_rate: int = SAMPLE_RATE) -> SpeakerMatch:
        """Comprueba si el audio es de la voz enrolada."""
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._verify, audio_data, sample_rate)

    @property
    def active(self) -> bool:
        """True si hay modelo y referencia cargados y se puede juzgar de verdad."""
        self._load()
        return self._session is not None and self._reference is not None

    @property
    def reference_path(self) -> Path:
        """Dónde vive el vector de la voz enrolada."""
        return Path(self._config.reference_path)

    def embedding_for(self, pcm: Any) -> Any:
        """Huella de un fragmento (float32 en [-1,1] a 16 kHz), o None.

        Público porque el enrolamiento la necesita para promediar varias.
        """
        self._load()
        if self._session is None:
            return None
        return self._embedding(pcm)

    def set_reference(self, vector: Any) -> Path:
        """Guarda la referencia y la deja activa sin reiniciar nada."""
        import numpy as np

        destino = self.reference_path
        destino.parent.mkdir(parents=True, exist_ok=True)
        np.save(destino, vector)
        self._reference = vector
        logger.info(f"Voz de referencia guardada en {destino}")
        return destino

    # -- internal helpers ----------------------------------------------------

    def _verify(self, audio_data: bytes, sample_rate: int) -> SpeakerMatch:
        if not self.active:
            return SpeakerMatch(True, None, "verificador inactivo")

        import numpy as np

        pcm = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        seconds = len(pcm) / sample_rate
        if seconds < MIN_SECONDS:
            return SpeakerMatch(True, None, f"audio corto ({seconds:.1f}s)")

        embedding = self._embedding(pcm)
        if embedding is None:
            return SpeakerMatch(True, None, "no se pudo calcular el embedding")

        similarity = float(embedding @ self._reference)
        threshold = self._config.threshold
        if seconds < SHORT_UTTERANCE_SECONDS:
            threshold *= SHORT_UTTERANCE_FACTOR

        accepted = similarity >= threshold
        if not accepted:
            logger.debug(f"Voz descartada: parecido {similarity:.2f} < {threshold:.2f}")
        return SpeakerMatch(accepted, similarity, f"umbral {threshold:.2f}")

    def _embedding(self, pcm: Any) -> Any:
        """Vector unitario de 256 dimensiones, o None si no se puede calcular."""
        import numpy as np

        feats = _fbank(pcm * 32768.0)
        if feats is None:
            return None
        vector = self._session.run(None, {"feats": feats[None]})[0][0]
        norm = np.linalg.norm(vector)
        return vector / norm if norm else None

    def _load(self) -> None:
        """Carga modelo y referencia una sola vez; si faltan, se queda inactivo."""
        if self._loaded:
            return
        self._loaded = True

        model = Path(self._config.model_path) if self._config.model_path else None
        reference = Path(self._config.reference_path) if self._config.reference_path else None

        if not model or not model.is_file():
            logger.info(f"Sin modelo de locutor en {model}: no se filtrará por voz")
            return
        if not reference or not reference.is_file():
            logger.info(f"Sin voz de referencia en {reference}: no se filtrará por voz")
            return

        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "El extra `speaker` es necesario para verificar la voz. "
                'Instalalo con: pip install -e ".[speaker]"'
            ) from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(model), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._reference = np.load(reference)
        logger.info(f"Verificación de locutor activa (umbral {self._config.threshold})")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _fbank(pcm: Any) -> Any:
    """80 bandas mel estilo kaldi, con normalización de media (CMN)."""
    import numpy as np

    try:
        import kaldi_native_fbank as knf
    except ImportError as exc:
        raise RuntimeError(
            "El extra `speaker` es necesario para verificar la voz. "
            'Instalalo con: pip install -e ".[speaker]"'
        ) from exc

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.dither = 0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80

    extractor = knf.OnlineFbank(opts)
    extractor.accept_waveform(SAMPLE_RATE, pcm.tolist())
    extractor.input_finished()
    if extractor.num_frames_ready == 0:
        return None

    frames = np.stack([extractor.get_frame(i) for i in range(extractor.num_frames_ready)])
    return (frames - frames.mean(0, keepdims=True)).astype(np.float32)
