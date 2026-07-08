"""FastAPI backend — submit a brief, get back a judged, provenance-stamped asset."""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from genblaze_core.agents.evaluator import Evaluator
from genblaze_core.models.enums import Modality
from genblaze_core.providers.base import BaseProvider
from genblaze_core.providers.params import ParamSurface
from genblaze_core.providers.spec import ModelSpec
from genblaze_core.testing import MockAudioProvider, MockProvider, MockVideoProvider
from genblaze_gmicloud import GMICloudAudioProvider, GMICloudImageProvider, GMICloudVideoProvider
from genblaze_gmicloud.models.audio import build_audio_registry
from genblaze_gmicloud.models.video import build_video_registry
from pydantic import BaseModel, Field

from .config import settings
from .evaluator import LLMJudgeEvaluator, NoJudgeEvaluator
from .pipeline import generate_and_store
from .pricing import estimate_total_cost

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


def _build_pixverse_video_provider(api_key: str | None) -> GMICloudVideoProvider:
    """GMICloudVideoProvider with a pixverse-v6-t2v override.

    The SDK's built-in Pixverse family allowlist only adds "quality" beyond
    the base video param surface — generate_audio_switch isn't in it, so
    passing it gets silently dropped (a WARNING log, not an error).
    Confirmed via prepare_payload(): a real generation came back with no
    audio track despite the flag being set. Registering an exact-match
    ModelSpec with an extended allowlist fixes it without touching the
    SDK's shipped registry.
    """
    registry = build_video_registry()
    surface = (
        ParamSurface.for_modality(Modality.VIDEO)
        .with_aliases(guidance_scale="cfg_scale")
        .extend("cfg_scale", "quality", "generate_audio_switch", "generate_multi_clip_switch")
    )
    registry.register(
        ModelSpec(
            model_id="pixverse-v6-t2v",
            modality=Modality.VIDEO,
            extras={"envelope_key": "payload"},
            **surface.build(),
        )
    )
    return GMICloudVideoProvider(api_key=api_key, models=registry)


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
        "real_provider": lambda api_key: _build_pixverse_video_provider(api_key),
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
    """Only avatar/lip-sync video models (e.g. heygen-avatar-4) need
    avatar_id + voice_id. Pure text-to-video models (e.g. pixverse-v6-t2v,
    the current GMI_VIDEO_MODEL) need nothing beyond the brief itself, so
    this is opt-in: set GMI_AVATAR_ID / GMI_AVATAR_VOICE_ID in .env only if
    GMI_VIDEO_MODEL is switched to an avatar-style model.
    """
    if settings.gmi_avatar_id and settings.gmi_avatar_voice_id:
        return {"avatar_id": settings.gmi_avatar_id, "voice_id": settings.gmi_avatar_voice_id}
    # pixverse-v6-t2v: the docs list these as having defaults, but GMI's
    # backend actually rejects a submit missing them outright (confirmed via
    # a real request — a clean 400 with no generation cost, not a guess).
    # duration=15 is this model's hard max (1-15s per its own docs) — as
    # close to "15-20s" as it can go. generate_audio_switch needs the
    # registry override above or it's silently dropped.
    return {
        "duration": 15,
        "aspect_ratio": "16:9",
        "quality": "540p",
        "generate_audio_switch": True,
    }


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


JobState = Literal["queued", "running", "succeeded", "failed"]


class Job(BaseModel):
    job_id: str
    status: JobState
    created_at: datetime
    result: GenerateResponse | None = None
    error: str | None = None


# Generation (especially video) can run for minutes — long enough that a
# single held-open HTTP request over a tunnel/flaky connection can get
# dropped mid-flight with nothing to show for it (confirmed: a real video
# request's connection died ~7 min in with no response ever reaching the
# browser). /generate now just queues a job and returns immediately; the
# frontend polls /jobs/{id}, so a dropped poll just retries on the next
# tick instead of losing the whole result. In-memory only — fine for a
# single-process demo; jobs don't survive a server restart.
_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()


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


def _run_generation_job(
    job_id: str,
    provider: BaseProvider,
    *,
    model: str,
    brief: str,
    modality: Modality,
    max_iterations: int,
    evaluator: Evaluator,
    judge_mode: str,
    store: bool,
    write_script: bool,
    extra_params: dict,
) -> None:
    with _jobs_lock:
        _jobs[job_id].status = "running"

    try:
        result = generate_and_store(
            provider,
            model=model,
            brief=brief,
            modality=modality,
            max_iterations=max_iterations,
            evaluator=evaluator,
            store=store,
            write_script=write_script,
            **extra_params,
        )
    except Exception as exc:  # boundary: surface provider/storage failures on the job record
        with _jobs_lock:
            _jobs[job_id].status = "failed"
            _jobs[job_id].error = str(exc)
        return

    last_evaluation = result.iterations[-1].evaluation
    assets = [
        AssetOut(url=asset.url, media_type=asset.media_type, sha256=asset.sha256)
        for step in result.final.run.steps
        for asset in step.assets
    ]
    # result.total_cost_usd sums step.cost_usd, which GMI's real providers
    # never populate — always reads $0 regardless of actual spend. Estimate
    # from published per-model pricing instead, across every retry attempt
    # (each one is separately billed, not just the final one).
    all_steps = [step for iteration in result.iterations for step in iteration.result.run.steps]
    estimated_cost = estimate_total_cost(all_steps)
    response = GenerateResponse(
        passed=result.passed,
        score=last_evaluation.score,
        feedback=last_evaluation.feedback,
        judge_mode=judge_mode,
        iterations=len(result.iterations),
        total_cost_usd=estimated_cost,
        run_id=result.final.run.run_id,
        canonical_hash=result.final.manifest.canonical_hash,
        assets=assets,
    )
    with _jobs_lock:
        _jobs[job_id].status = "succeeded"
        _jobs[job_id].result = response


@app.post("/generate", status_code=202)
def generate(req: GenerateRequest, background_tasks: BackgroundTasks) -> dict:
    # Fail fast, synchronously, on cheap config problems (missing key/model
    # slug) — no reason to make the caller poll a job for those.
    provider, model, modality, extra_params = _build_provider(req.use_real_provider, req.media_type)
    evaluator, judge_mode = _build_evaluator(req.brief)

    # MockProvider's asset URLs aren't real, fetchable files, so storing them
    # would just fail the B2 upload — only persist real generations.
    store = req.use_real_provider and settings.storage_ready
    # Only worth an extra LLM call when something will actually speak the
    # result: audio (always spoken) and avatar-style video (speaks
    # input_text). A pure text-to-video model like pixverse-v6-t2v wants a
    # visual scene description as its prompt, not a spoken ad script.
    write_script = req.use_real_provider and (
        req.media_type == "audio" or (req.media_type == "video" and "avatar_id" in extra_params)
    )

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = Job(job_id=job_id, status="queued", created_at=datetime.now(timezone.utc))

    background_tasks.add_task(
        _run_generation_job,
        job_id,
        provider,
        model=model,
        brief=req.brief,
        modality=modality,
        max_iterations=req.max_iterations,
        evaluator=evaluator,
        judge_mode=judge_mode,
        store=store,
        write_script=write_script,
        extra_params=extra_params,
    )
    return {"job_id": job_id}


@app.get("/jobs/{job_id}", response_model=Job)
def job_status(job_id: str) -> Job:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job id.")
    return job


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_FRONTEND_DIR / "index.html")
