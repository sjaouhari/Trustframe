"""FastAPI backend — submit a brief, get back a judged, provenance-stamped asset."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from genblaze_core.agents.evaluator import Evaluator
from genblaze_core.models.enums import Modality
from genblaze_core.providers.base import BaseProvider
from genblaze_core.providers.params import ParamSurface
from genblaze_core.providers.spec import ModelSpec
from genblaze_core.testing import MockAudioProvider, MockProvider, MockVideoProvider
from genblaze_gmicloud import GMICloudAudioProvider, GMICloudImageProvider, GMICloudVideoProvider
from genblaze_gmicloud.models.audio import build_audio_registry
from pydantic import BaseModel, Field

from .config import settings
from .evaluator import LLMJudgeEvaluator, NoJudgeEvaluator
from .pipeline import generate_and_store

app = FastAPI(title="TrustFrame")

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

MediaType = Literal["image", "video", "audio"]


def _build_inworld_audio_provider(api_key: str | None) -> GMICloudAudioProvider:
    """GMICloudAudioProvider with an inworld-tts-2 override.

    The SDK's built-in TTS family surface has no prompt->text alias (it
    always sends the step's prompt as "prompt"), but Inworld's API requires
    the field to be named "text". Registering an exact-match ModelSpec for
    this one slug fixes that without touching the SDK's shipped registry.
    """
    registry = build_audio_registry()
    surface = ParamSurface.for_modality(Modality.AUDIO).with_aliases(voice="voice_id", prompt="text")
    registry.register(
        ModelSpec(
            model_id="inworld-tts-2",
            modality=Modality.AUDIO,
            extras={"envelope_key": "payload", "is_music": False},
            **surface.build(),
        )
    )
    return GMICloudAudioProvider(api_key=api_key, models=registry)

# One place mapping a media type to: its Modality, its mock stand-in, its
# real GMICloud provider class, and which .env var holds the real model slug.
_MEDIA_CONFIG: dict[MediaType, dict] = {
    "image": {
        "modality": Modality.IMAGE,
        "mock_provider": MockProvider,
        "real_provider": GMICloudImageProvider,
        "model_setting": "gmi_image_model",
        "env_var": "GMI_IMAGE_MODEL",
        "real_extra_params": lambda: {},
    },
    "video": {
        "modality": Modality.VIDEO,
        "mock_provider": MockVideoProvider,
        "real_provider": GMICloudVideoProvider,
        "model_setting": "gmi_video_model",
        "env_var": "GMI_VIDEO_MODEL",
        "real_extra_params": lambda: _video_extra_params(),
    },
    "audio": {
        "modality": Modality.AUDIO,
        "mock_provider": MockAudioProvider,
        "real_provider": lambda api_key: _build_inworld_audio_provider(api_key),
        "model_setting": "gmi_audio_model",
        "env_var": "GMI_AUDIO_MODEL",
        # inworld-tts-2 requires voice_id; "Dennis" is a real confirmed
        # voice name from GMI's own docs example.
        "real_extra_params": lambda: {"voice_id": "Dennis"},
    },
}


def _video_extra_params() -> dict:
    """heygen-avatar-4 requires avatar_id + voice_id specific to your HeyGen
    library — GMI's docs example IDs are a different account's and 400/fail
    for everyone else (confirmed: two real attempts both failed with them).
    Set GMI_AVATAR_ID / GMI_AVATAR_VOICE_ID in .env with real ones from the
    "Try it now" playground on the heygen-avatar-4 page in GMI's console.
    """
    if not settings.gmi_avatar_id or not settings.gmi_avatar_voice_id:
        raise HTTPException(
            400,
            "Set GMI_AVATAR_ID and GMI_AVATAR_VOICE_ID in .env to real IDs from "
            "your HeyGen avatar library first (see the heygen-avatar-4 'Try it "
            "now' playground in GMI's console).",
        )
    return {"avatar_id": settings.gmi_avatar_id, "voice_id": settings.gmi_avatar_voice_id}


class GenerateRequest(BaseModel):
    brief: str = Field(min_length=1, max_length=2000)
    media_type: MediaType = Field(default="image")
    max_iterations: int = Field(default=3, ge=1, le=5)
    use_real_provider: bool = Field(
        default=False,
        description="If true, generate with the real GMI Cloud model instead of MockProvider.",
    )


class AssetOut(BaseModel):
    url: str
    media_type: str
    sha256: str | None = None


class GenerateResponse(BaseModel):
    passed: bool
    score: float | None
    feedback: str | None
    judge_mode: str
    iterations: int
    total_cost_usd: float
    run_id: str
    canonical_hash: str
    assets: list[AssetOut]


def _build_provider(
    use_real: bool, media_type: MediaType
) -> tuple[BaseProvider, str, Modality, dict]:
    cfg = _MEDIA_CONFIG[media_type]
    if not use_real:
        return cfg["mock_provider"](), "mock-model", cfg["modality"], {}
    if not settings.gmi_ready:
        raise HTTPException(400, "GMI_API_KEY isn't set — can't use the real provider yet.")
    model = getattr(settings, cfg["model_setting"])
    if not model:
        raise HTTPException(
            400, f"Set {cfg['env_var']} in .env to a real GMI Cloud {media_type} model slug first."
        )
    provider = cfg["real_provider"](api_key=settings.gmi_api_key)
    return provider, model, cfg["modality"], cfg["real_extra_params"]()


def _build_evaluator(brief: str) -> tuple[Evaluator, str]:
    if settings.gmi_ready:
        return LLMJudgeEvaluator(brief), "llm"
    return NoJudgeEvaluator(), "none (no GMI_API_KEY set — accepted on generation success)"


@app.get("/health")
def health() -> dict:
    return {"storage_ready": settings.storage_ready, "gmi_ready": settings.gmi_ready}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    provider, model, modality, extra_params = _build_provider(req.use_real_provider, req.media_type)
    evaluator, judge_mode = _build_evaluator(req.brief)

    # MockProvider's asset URLs aren't real, fetchable files, so storing them
    # would just fail the B2 upload — only persist real generations.
    store = req.use_real_provider and settings.storage_ready
    # Only worth an extra LLM call when something will actually speak the
    # result — skip it for image, and for mock runs where the "generation"
    # ignores the text anyway.
    write_script = req.use_real_provider and req.media_type in ("audio", "video")

    try:
        result = generate_and_store(
            provider,
            model=model,
            brief=req.brief,
            modality=modality,
            max_iterations=req.max_iterations,
            evaluator=evaluator,
            store=store,
            write_script=write_script,
            **extra_params,
        )
    except Exception as exc:  # boundary: surface provider/storage failures as a clean 500
        raise HTTPException(500, str(exc)) from exc

    last_evaluation = result.iterations[-1].evaluation
    assets = [
        AssetOut(url=asset.url, media_type=asset.media_type, sha256=asset.sha256)
        for step in result.final.run.steps
        for asset in step.assets
    ]
    return GenerateResponse(
        passed=result.passed,
        score=last_evaluation.score,
        feedback=last_evaluation.feedback,
        judge_mode=judge_mode,
        iterations=len(result.iterations),
        total_cost_usd=result.total_cost_usd,
        run_id=result.final.run.run_id,
        canonical_hash=result.final.manifest.canonical_hash,
        assets=assets,
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_FRONTEND_DIR / "index.html")
