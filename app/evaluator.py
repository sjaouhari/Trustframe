"""LLM judge — scores a pipeline's generated assets against a creative brief."""
from __future__ import annotations

from pydantic import BaseModel, Field

from genblaze_core.agents.evaluator import EvaluationResult, Evaluator
from genblaze_core.exceptions import ProviderError
from genblaze_core.pipeline.result import PipelineResult
from genblaze_gmicloud import chat

from .config import settings

# Must be vision-capable — the judge attaches generated images as
# image_url content blocks, and a text-only model 400s on that ("Model
# do not support image input"). openai/gpt-4o-mini was tried first but
# was persistently 429-overloaded on GMI's fleet on 2026-07-07; this one
# was confirmed live (text + real image fetch+describe) the same day.
# Fleet shifts — re-verify with examples/check_gmi.py if this ever fails.
DEFAULT_JUDGE_MODEL = "google/gemini-3.1-flash-lite-preview"


class JudgeVerdict(BaseModel):
    """Structured output we force the judge model to produce via response_format."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0, description="0 = fails the brief, 1 = perfect match.")
    feedback: str = Field(description="One or two sentences a retry step could act on.")
    issues: list[str] = Field(default_factory=list, description="Specific problems found, if any.")


class LLMJudgeEvaluator(Evaluator):
    """Judges a PipelineResult's assets against ``brief`` using a GMI Cloud chat model.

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

        assets = [asset for step in result.succeeded_steps() for asset in step.assets]
        if not assets:
            return EvaluationResult(passed=False, feedback="No assets were generated.")

        content: list[dict] = [{"type": "text", "text": self._build_prompt(assets)}]
        for asset in assets:
            if asset.media_type and asset.media_type.startswith("image/"):
                content.append({"type": "image_url", "image_url": {"url": asset.url}})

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

    def _build_prompt(self, assets: list) -> str:
        asset_lines = "\n".join(f"- {a.media_type}: {a.url}" for a in assets)
        return (
            "You are a strict creative-quality judge. Score how well the "
            "generated asset(s) below satisfy the brief.\n\n"
            f"Brief:\n{self._brief}\n\n"
            f"Generated asset(s):\n{asset_lines}\n\n"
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
