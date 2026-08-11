"""Cutting into sentences and checking that what was said can be pronounced.

This lives in module 4 and not in the benchmark harness because both things are
part of the contract with module 3: it is handed whole sentences, and they have to
be sentences a voice engine knows how to read out loud.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# End of sentence: a period, question or exclamation mark followed by a space or
# by the end of the text. The negative lookbehind avoids cutting inside decimals
# ("2.5") and after initials.
_SENTENCE_END = re.compile(r"(?<![0-9A-Z])([.!?…])(?=\s|$)")

# Abbreviations that carry a period without ending a sentence
_ABBREVIATIONS = ("sr.", "sra.", "dr.", "dra.", "etc.", "vs.", "p.ej.", "ej.")

_MARKDOWN = (
    re.compile(r"```"),  # code block
    re.compile(r"(?m)^\s{0,3}[-*+]\s+"),  # bullet
    re.compile(r"(?m)^\s{0,3}\d+[.)]\s+"),  # numbered list
    re.compile(r"(?m)^\s{0,3}#{1,6}\s+"),  # heading
    re.compile(r"\*\*[^*\n]+\*\*"),  # bold
    re.compile(r"`[^`\n]+`"),  # inline code
    re.compile(r"\[[^\]\n]+\]\([^)\n]+\)"),  # link
    re.compile(r"(?m)^\s*\|.*\|\s*$"),  # table
)

# Emoji and decorative symbol ranges. They cannot be pronounced: either they are
# dropped or the engine reads their English name out loud, and both are bad.
_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff⬀-⯿️]")


def split_sentences(text: str) -> list[str]:
    """Splits a text into whole sentences, keeping the punctuation."""
    phrases: list[str] = []
    rest = text
    while True:
        phrase, rest = _first_sentence(rest)
        if phrase is None:
            break
        phrases.append(phrase)
    queue = rest.strip()
    if queue:
        phrases.append(queue)
    return phrases


def _first_sentence(buffer: str) -> tuple[str | None, str]:
    """Returns (complete sentence, remainder) or (None, buffer) if there isn't one yet."""
    for match in _SENTENCE_END.finditer(buffer):
        cut = match.end()
        candidate = buffer[:cut].strip()
        if candidate and not candidate.lower().endswith(_ABBREVIATIONS):
            return candidate, buffer[cut:]
    return None, buffer


def sentence_buffer() -> Callable[[str | None], list[str]]:
    """Accumulates chunks from a stream and releases whole sentences.

    It is used like this, so speaking can start while the model is still
    writing:

        feed = sentence_buffer()
        for chunk in stream:
            for phrase in feed(chunk):
                await voice.say(phrase)
        for phrase in feed(None):   # None closes it and releases what is left
            await voice.say(phrase)
    """
    pending_text = ""

    def feed(chunk: str | None) -> list[str]:
        nonlocal pending_text
        if chunk is None:
            queue = pending_text.strip()
            pending_text = ""
            return [queue] if queue else []

        pending_text += chunk
        released = []
        while True:
            phrase, rest = _first_sentence(pending_text)
            if phrase is None:
                break
            pending_text = rest
            released.append(phrase)
        return released

    return feed


def has_markdown(text: str) -> bool:
    """Whether it carries anything that cannot be pronounced out loud."""
    return any(pattern.search(text) for pattern in _MARKDOWN)


def has_emoji(text: str) -> bool:
    return bool(_EMOJI.search(text))


def looks_spanish(text: str) -> bool:
    """Cheap heuristic to catch replies that drifted into English.

    It does not try to detect the language: it only looks for English function
    words, which is how the real failure shows up —the model starts in Spanish
    and wanders off— and which no normal Spanish text contains.
    """
    words = set(re.findall(r"[a-záéíóúñü]+", text.lower()))
    if not words:
        return True
    english = {"the", "and", "you", "your", "with", "that", "this", "have", "here", "would"}
    spanish = {"que", "de", "la", "el", "en", "un", "una", "por", "para", "con", "no", "te"}
    return len(words & spanish) >= len(words & english)


def is_speakable(text: str, *, max_sentences: int = 3) -> tuple[bool, list[str]]:
    """Checks that a reply is fit to be said out loud.

    Returns whether it passes and, if not, why. The reasons pile up: one reply
    can fail for several things at once and it is worth seeing them all.
    """
    reasons = []
    if not text.strip():
        return False, ["empty"]
    if has_markdown(text):
        reasons.append("markdown")
    if has_emoji(text):
        reasons.append("emojis")
    if len(split_sentences(text)) > max_sentences:
        reasons.append("too long")
    if not looks_spanish(text):
        reasons.append("not Spanish")
    return not reasons, reasons
