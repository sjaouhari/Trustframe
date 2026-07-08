"""AI commercial-script writer — turns a brief into spoken-word ad copy.

TTS/avatar-video providers speak whatever text they're given verbatim. Feed
them the raw brief ("A playful audio for a music business...") and that is
literally what gets read aloud. This module asks an LLM to write an actual
short commercial script for the brief instead, in the 15-30 second spoken
range, and that script is what gets sent to the provider.
"""
from __future__ import annotations

from genblaze_gmicloud import chat

from .config import settings

# Reuses a model already confirmed live in this session (see
# examples/check_gmi.py) rather than a vision-only or currently-overloaded
# one — script writing is plain text, no image input involved.
DEFAULT_SCRIPT_MODEL = "google/gemini-3.1-flash-lite-preview"

# ~150 spoken words/minute is a standard commercial VO pace -> 2.5 words/sec.
_MIN_WORDS = 38  # ~15s
_MAX_WORDS = 75  # ~30s


def write_commercial_script(brief: str, *, model: str = DEFAULT_SCRIPT_MODEL) -> str:
    """Turn a creative brief into a ~15-30s spoken commercial script."""
    response = chat(
        model,
        prompt=(
            "Write a punchy radio-commercial voiceover script for the brief "
            f"below. Target {_MIN_WORDS}-{_MAX_WORDS} words — read aloud at a "
            "natural pace that's roughly 15 to 30 seconds. Output ONLY the "
            "words to be spoken: no scene directions, no sound-effect notes, "
            "no quotation marks, no labels like 'Script:'.\n\n"
            f"Brief: {brief}"
        ),
        temperature=0.8,
        max_tokens=200,
        api_key=settings.gmi_api_key,
    )
    return response.text.strip()
