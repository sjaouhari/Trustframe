"""Centralized environment configuration."""
from __future__ import annotations
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

@dataclass(frozen=True)
class Settings:
    b2_key_id: str | None = os.getenv("B2_KEY_ID")
    b2_app_key: str | None = os.getenv("B2_APP_KEY")
    b2_bucket: str | None = os.getenv("B2_BUCKET")
    b2_region: str | None = os.getenv("B2_REGION")
    gmi_api_key: str | None = os.getenv("GMI_API_KEY")
    gmi_image_model: str | None = os.getenv("GMI_IMAGE_MODEL")
    gmi_video_model: str | None = os.getenv("GMI_VIDEO_MODEL")
    gmi_audio_model: str | None = os.getenv("GMI_AUDIO_MODEL")

    @property
    def storage_ready(self) -> bool:
        return bool(self.b2_key_id and self.b2_app_key and self.b2_bucket)
    @property
    def gmi_ready(self) -> bool:
        return bool(self.gmi_api_key)

settings = Settings()