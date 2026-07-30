"""Caso de uso: un turno completo de conversación por voz (STT → LLM → TTS).

Vive en `application/` y no en el adapter de UI para que cualquier interfaz (CLI,
Streamlit, API) ejecute exactamente el mismo flujo, y para poder testearlo con
dobles de los ports.
"""

from __future__ import annotations

from dataclasses import dataclass

from fluent_speak.domain.model.conversation import Conversation, ConversationStatus
from fluent_speak.domain.port.stt_port import Transcript
from fluent_speak.domain.port.tts_port import SynthesisResult
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "Eres un asistente de programación que responde por voz. "
    "Sé breve y directo: tres o cuatro frases como mucho. "
    "Evita listas, tablas y bloques de código salvo que te los pidan explícitamente, "
    "porque tu respuesta se va a leer en voz alta."
)


@dataclass
class VoiceTurn:
    """Resultado de un turno de conversación."""

    transcript: Transcript
    response: str
    synthesis: SynthesisResult


async def run_voice_turn(
    providers,
    conversation: Conversation,
    audio_data: bytes,
    *,
    service: ConversationService | None = None,
    language: str | None = None,
    model: str | None = None,
    voice: str | None = None,
    max_history: int = 20,
) -> VoiceTurn | None:
    """Transcribe el audio, pide respuesta al LLM y la sintetiza.

    Args:
        providers: Bundle con `.stt`, `.llm` y `.tts` (ver `application.providers`).
        conversation: Conversación a la que se añaden los mensajes del turno.
        audio_data: Audio grabado del usuario.
        service: Servicio de dominio a usar (por defecto uno nuevo).
        language: Idioma forzado para el STT (None = autodetectar).
        model: Modelo del LLM (None = el del provider).
        voice: Voz del TTS (None = la del provider).
        max_history: Mensajes máximos a mantener en el contexto del LLM.

    Returns:
        VoiceTurn con transcripción, respuesta y audio; None si el audio no
        contenía texto reconocible.
    """
    service = service or ConversationService()
    previous_status = conversation.status

    try:
        conversation.status = ConversationStatus.PROCESSING

        transcript = await providers.stt.transcribe(audio_data, language=language)
        if not transcript.text.strip():
            logger.info("Audio sin texto reconocible; se descarta el turno")
            return None

        service.add_user_message(conversation, transcript.text)
        service.truncate_to_context_window(conversation, max_messages=max_history)

        response = await providers.llm.generate(conversation.messages, model=model)
        service.add_assistant_message(conversation, response)

        conversation.status = ConversationStatus.SPEAKING
        synthesis = await providers.tts.synthesize(response, voice=voice)

        return VoiceTurn(transcript=transcript, response=response, synthesis=synthesis)
    finally:
        conversation.status = previous_status
