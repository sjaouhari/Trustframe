"""Diagnostic: confirm GMI_API_KEY works and list available models.

Run it, then paste the output back into the chat with Claude so it can
confirm the key is valid and help you pick a real GMI_IMAGE_MODEL slug.

Listing the model catalog is free — this script makes no generation or
chat call, so it costs no credits.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from app.config import settings

print(f"gmi_ready: {settings.gmi_ready}")
print(f"storage_ready: {settings.storage_ready}")

if not settings.gmi_ready:
    print("\nGMI_API_KEY is not set in .env — nothing more to check.")
    raise SystemExit(0)

resp = httpx.get(
    "https://api.gmi-serving.com/v1/models",
    headers={"Authorization": f"Bearer {settings.gmi_api_key}"},
    timeout=20.0,
)
print(f"\nGET /v1/models -> {resp.status_code}")

if resp.status_code != 200:
    print(resp.text[:1000])
    raise SystemExit(1)

models = resp.json().get("data", [])
print(f"{len(models)} model(s) available:\n")
for m in models:
    print(f"- {m.get('id')}")
