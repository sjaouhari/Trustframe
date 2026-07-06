"""FastAPI backend — submit a brief, get back a judged, provenance-stamped asset."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from genblaze_core.agents.evaluator import Evaluator
from genblaze_core.providers.base import BaseProvider
from genblaze_core.testing import MockProvider
from genblaze_gmicloud import GMICloudImageProvider
from pydantic import BaseModel, Field

from .config import settings
from .evaluator import LLMJudgeEvaluator, NoJudgeEvaluator
from .pipeline import generate_and_store

app = FastAPI(title="TrustFrame")

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class GenerateRequest(BaseModel):
    brief: str = Field(min_length=1, max_length=2000)
    max_iterations: int = Field(default=3, ge=1, le=5)
    use_real_provider: bool = Field(
        default=False,
        description="If true, generate with the real GMI Cloud image model instead of MockProvider.",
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


def _build_provider(use_real: bool) -> tuple[BaseProvider, str]:
    if not use_real:
        return MockProvider(name="mock"), "mock-model"
    if not settings.gmi_ready:
        raise HTTPException(400, "GMI_API_KEY isn't set — can't use the real provider yet.")
    if not settings.gmi_image_model:
        raise HTTPException(
            400, "Set GMI_IMAGE_MODEL in .env to a real GMI Cloud image model slug first."
        )
    return GMICloudImageProvider(api_key=settings.gmi_api_key), settings.gmi_image_model


def _build_evaluator(brief: str) -> tuple[Evaluator, str]:
    if settings.gmi_ready:
        return LLMJudgeEvaluator(brief), "llm"
    return NoJudgeEvaluator(), "none (no GMI_API_KEY set — accepted on generation success)"


@app.get("/health")
def health() -> dict:
    return {"storage_ready": settings.storage_ready, "gmi_ready": settings.gmi_ready}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    provider, model = _build_provider(req.use_real_provider)
    evaluator, judge_mode = _build_evaluator(req.brief)

    # MockProvider's asset URLs aren't real, fetchable files, so storing them
    # would just fail the B2 upload — only persist real generations.
    store = req.use_real_provider and settings.storage_ready

    try:
        result = generate_and_store(
            provider,
            model=model,
            brief=req.brief,
            max_iterations=req.max_iterations,
            evaluator=evaluator,
            store=store,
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
