"""LLM judge — scores a pipeline's generated assets against a creative brief."""
from __future__ import annotations

import base64
import logging

import httpx
from pydantic import BaseModel, Field

from genblaze_core.agents.evaluator import EvaluationResult, Evaluator
from genblaze_core.exceptions import ProviderError
from genblaze_core.models.asset import Asset
from genblaze_core.models.step import Step
from genblaze_core.pipeline.result import PipelineResult
from genblaze_gmicloud import chat

from .config import settings

logger = logging.getLogger("trustframe.evaluator")

# Handles text + vision + audio input, which is exactly what the judge needs
# (image and audio assets both get attached below). openai/gpt-4o-mini was
# tried first but was persistently 429-overloaded on GMI's fleet on
# 2026-07-07; this one was confirmed live for text, real-image, and
# real-audio understanding the same/next day (see examples/check_gmi.py to
# re-verify — fleet shifts).
DEFAULT_JUDGE_MODEL = "google/gemini-3.1-flash-lite-preview"

# Timeout for the judge's own fetch of an asset it's about to embed.
_ASSET_FETCH_TIMEOUT = 30.0


class JudgeVerdict(BaseModel):
    """Structured output we force the judge model to produce via response_format."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0, description="0 = fails the brief, 1 = perfect match.")
    feedback: str = Field(description="One or two sentences a retry step could act on.")
    issues: list[str] = Field(default_factory=list, description="Specific problems found, if any.")


class LLMJudgeEvaluator(Evaluator):
    """Judges a PipelineResult's assets against ``brief`` using a GMI Cloud chat model.

    Images, audio, and video are embedded as base64 ``data:`` URIs rather
    than passed as hosted links — B2's S3-compatible endpoint has no real
    ``robots.txt`` (unauthenticated requests 403), which some providers'
    crawlers (Gemini/Vertex AI) treat as "blocked" even though the asset
    itself is presigned and fetchable. Embedding sidesteps that entirely:
    we fetch the bytes ourselves (an authenticated/presigned GET, not a
    crawl) and hand them to the model directly.

    Args:
        brief: The creative brief the generated assets are supposed to satisfy.
        model: GMI Cloud model id to use as the judge.
        threshold: Minimum score (0-1) required to pass, in addition to the
            model's own ``passed`` verdict.
    """

    def __init__(
        self,
        brief: str,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        threshold: float = 0.7,
    ) -> None:
        self._brief = brief
        self._model = model
        self._threshold = threshold

    def evaluate(self, result: PipelineResult) -> EvaluationResult:
        if result.failed_steps():
            return EvaluationResult(passed=False, feedback=result.error_summary())

        steps = result.succeeded_steps()
        assets = [asset for step in steps for asset in step.assets]
        if not assets:
            return EvaluationResult(passed=False, feedback="No assets were generated.")

        content: list[dict] = [{"type": "text", "text": self._build_prompt(steps, assets)}]
        for asset in assets:
            block = self._asset_content_block(asset)
            if block is not None:
                content.append(block)

        # The assets were already generated (and paid for) by the time we get
        # here — a judge-call failure must not crash the whole AgentLoop and
        # lose them. Fail closed (so a retry is attempted / the loop still
        # completes and can store the result) instead of raising.
        try:
            response = chat(
                self._model,
                messages=[{"role": "user", "content": content}],
                response_format=JudgeVerdict,
                temperature=0,
                max_tokens=500,
                api_key=settings.gmi_api_key,
            )
        except ProviderError as exc:
            return EvaluationResult(passed=False, feedback=f"Judge call failed: {exc}")

        try:
            verdict = JudgeVerdict.model_validate_json(response.text)
        except ValueError:
            # The model ignored response_format (happens on some hosted
            # models) — fail closed instead of crashing the agent loop.
            return EvaluationResult(
                passed=False,
                feedback=f"Judge returned non-JSON output: {response.text[:200]}",
            )

        return EvaluationResult(
            passed=verdict.passed and verdict.score >= self._threshold,
            score=verdict.score,
            feedback=verdict.feedback,
            metadata={"issues": verdict.issues, "judge_model": response.model},
        )

    def _asset_content_block(self, asset: Asset) -> dict | None:
        media_type = asset.media_type or ""
        if media_type.startswith("image/"):
            data_uri = self._to_data_uri(asset.url, media_type)
            return {"type": "image_url", "image_url": {"url": data_uri}} if data_uri else None
        if media_type.startswith("audio/"):
            data_uri = self._to_data_uri(asset.url, media_type)
            if data_uri:
                return {"type": "audio_url", "audio_url": {"url": data_uri, "media_type": media_type}}
        if media_type.startswith("video/"):
            data_uri = self._to_data_uri(asset.url, media_type)
            if data_uri:
                return {"type": "video_url", "video_url": {"url": data_uri, "media_type": media_type}}
        return None

    def _to_data_uri(self, url: str, media_type: str) -> str | None:
        if url.startswith("data:"):
            return url
        try:
            resp = httpx.get(url, timeout=_ASSET_FETCH_TIMEOUT)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            # Degrade to text-only judging rather than failing the whole
            # evaluation over one unfetchable asset.
            logger.warning("Judge couldn't fetch asset %s: %s", url, exc)
            return None
        encoded = base64.b64encode(resp.content).decode()
        return f"data:{media_type};base64,{encoded}"

    def _build_prompt(self, steps: list[Step], assets: list[Asset]) -> str:
        asset_lines = "\n".join(f"- {a.media_type}: {a.url}" for a in assets)
        scripts = [
            script
            for step in steps
            if (script := (step.params.get("text") or step.params.get("input_text")))
        ]
        script_block = ""
        if scripts:
            script_block = "\n\nSpoken script (what the voice/avatar was told to say):\n" + "\n".join(
                scripts
            )
        return (
            "You are a strict creative-quality judge. The asset(s) below are "
            "attached directly to this message (as image or audio content) — "
            "look at / listen to them yourself rather than guessing from the "
            "URL or filename. Score how well they satisfy the brief.\n\n"
            f"Brief:\n{self._brief}\n\n"
            f"Generated asset(s):\n{asset_lines}"
            f"{script_block}\n\n"
            "Respond with JSON only: passed (bool), score (0.0-1.0), "
            "feedback (short, actionable), issues (list of specific problems, "
            "empty if none)."
        )


class NoJudgeEvaluator(Evaluator):
    """Zero-cost stand-in for :class:`LLMJudgeEvaluator`.

    Makes no network call at all — passes as soon as the pipeline produces
    at least one asset. Use this when no GMI Cloud credits/key are available
    so the rest of the app (generation, storage, manifests) is still
    demoable end-to-end. Swap in :class:`LLMJudgeEvaluator` once real
    judging is affordable; nothing else in the pipeline changes.
    """

    def evaluate(self, result: PipelineResult) -> EvaluationResult:
        if result.failed_steps():
            return EvaluationResult(passed=False, feedback=result.error_summary())
        assets = [asset for step in result.succeeded_steps() for asset in step.assets]
        if not assets:
            return EvaluationResult(passed=False, feedback="No assets were generated.")
        return EvaluationResult(
            passed=True,
            score=1.0,
            feedback="No LLM judge configured — accepted on successful generation.",
        )
