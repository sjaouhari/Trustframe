"""Cost estimation — GMI's SDK never populates step.cost_usd (its own code
notes "GMICloud fleet shifts; let callers compute when needed"), so
total_cost_usd was always reading $0 regardless of real spend. This
estimates cost ourselves from the per-model pricing published on each
model's GMI Cloud docs page.

These are estimates, not authoritative billing — GMI's actual invoice is
ground truth. Re-check the source prices if a model or its pricing changes.
"""
from __future__ import annotations

from genblaze_core.models.step import Step

# $/image — Seedream docs: "$0.035 per output image".
_IMAGE_PRICE_PER_IMAGE = {"seedream-5.0-lite": 0.035}

# $/1000 characters of input text — Inworld TTS 2 docs: "$0.01 per 1000 character".
_AUDIO_PRICE_PER_1000_CHARS = {"inworld-tts-2": 0.01}

# $/second of output video. Pixverse docs: "$0.035" flat per second.
# HeyGen docs: "$0.05/sec (Photo Avatar), $0.0667/sec (Digital Twin/Studio)"
# — uses the higher tier since we can't tell which avatar type is active.
_VIDEO_PRICE_PER_SECOND = {"pixverse-v6-t2v": 0.035, "heygen-avatar-4": 0.0667}


def estimate_step_cost(step: Step) -> float | None:
    """Best-effort cost estimate for one generation step.

    Returns None if the model isn't in the pricing table (unknown/mock
    model) — callers should treat that as "unknown", not "free".
    """
    model = step.model

    if model in _IMAGE_PRICE_PER_IMAGE:
        count = step.params.get("max_images") or 1
        return _IMAGE_PRICE_PER_IMAGE[model] * count

    if model in _AUDIO_PRICE_PER_1000_CHARS:
        spoken_text = step.params.get("text") or step.prompt or ""
        return _AUDIO_PRICE_PER_1000_CHARS[model] * (len(spoken_text) / 1000)

    if model in _VIDEO_PRICE_PER_SECOND:
        duration = step.params.get("duration")
        if duration is None:
            return None
        return _VIDEO_PRICE_PER_SECOND[model] * duration

    return None


def estimate_total_cost(steps: list[Step]) -> float:
    """Sum per-step estimates across every step (all retry attempts, not
    just the final one — each attempt is separately billed). Steps with an
    unknown model contribute 0 rather than breaking the total.
    """
    return sum(estimate_step_cost(step) or 0.0 for step in steps)
