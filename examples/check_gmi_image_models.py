"""Probe candidate GMI Cloud image model slugs without spending generation credits.

GMICloud has no authoritative GET /models for image models (unlike chat).
`provider.validate_model(slug)` instead fires an "empty payload" probe
request that GMI rejects with 400 (slug exists) or 404 (slug doesn't exist)
before ever reaching a real generation job — so this costs nothing beyond
an audit-log entry on your account.

Run it, then paste the output back into the chat so Claude can pick a
confirmed-live slug for GMI_IMAGE_MODEL.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from genblaze_gmicloud import GMICloudImageProvider

from app.config import settings

if not settings.gmi_ready:
    print("GMI_API_KEY is not set in .env — nothing to probe.")
    raise SystemExit(0)

# Slugs pulled from genblaze_gmicloud's own family patterns/examples, plus
# plausible names for the model families mentioned in its docstrings
# (Seedream, Gemini Flash Image, FLUX-Kontext, Reve, Bria). Fleet shifts
# fast, so some of these may be dead — that's exactly what we're checking.
CANDIDATES = [
    "bria-genfill",
    "bria-eraser",
    "bria-fibo-blend",
    "bria-fibo-relight",
    "bria-fibo-restore",
    "seededit-3-0-i2i-250628",
    "reve-edit-20250915",
    "reve-edit-fast-20251030",
    "reve-remix-20250915",
    "reve-remix-fast-20251030",
    "reve-create-20250915",
    "seedream-3-0-t2i",
    "seedream-4-0-t2i",
    "flux-kontext-pro",
    "flux-kontext-max",
    "gemini-2.5-flash-image",
]

provider = GMICloudImageProvider(api_key=settings.gmi_api_key)

for slug in CANDIDATES:
    result = provider.validate_model(slug)
    print(f"{slug:35s} -> {result.outcome.value}")
