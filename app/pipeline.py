"""AgentLoop wiring — generate, judge against the brief, retry, then store to B2."""
from __future__ import annotations

from typing import Any

from genblaze_core.agents.evaluator import Evaluator
from genblaze_core.agents.loop import AgentContext, AgentLoop, AgentResult
from genblaze_core.models.enums import Modality
from genblaze_core.pipeline.pipeline import Pipeline
from genblaze_core.providers.base import BaseProvider

from .evaluator import LLMJudgeEvaluator
from .storage import get_storage_sink


def build_agent_loop(
    provider: BaseProvider,
    *,
    model: str,
    brief: str,
    modality: Modality = Modality.IMAGE,
    max_iterations: int = 3,
    judge_threshold: float = 0.7,
    evaluator: Evaluator | None = None,
    **step_params: Any,
) -> AgentLoop:
    """Build (but don't run) an AgentLoop that generates against ``brief``.

    Each retry folds the previous attempt's judge feedback into the prompt,
    so the model gets a concrete correction instead of just re-rolling the
    dice on the same prompt. Pass ``evaluator=`` to swap in a different
    judge (e.g. ``NoJudgeEvaluator`` when no GMI credits are available);
    defaults to the real LLM judge.
    """

    def pipeline_factory(ctx: AgentContext) -> Pipeline:
        prompt = brief
        if ctx.last_evaluation and ctx.last_evaluation.feedback:
            prompt = (
                f"{brief}\n\n"
                "Your previous attempt did not pass review. Fix this: "
                f"{ctx.last_evaluation.feedback}"
            )
        return Pipeline(f"trustframe-iter-{ctx.iteration}").step(
            provider, model=model, prompt=prompt, modality=modality, **step_params
        )

    resolved_evaluator = evaluator or LLMJudgeEvaluator(brief, threshold=judge_threshold)
    return AgentLoop(pipeline_factory, resolved_evaluator, max_iterations=max_iterations)


def generate_and_store(
    provider: BaseProvider,
    *,
    model: str,
    brief: str,
    store: bool = True,
    **kwargs: Any,
) -> AgentResult:
    """Run the generate/evaluate/retry loop and persist the final attempt to B2.

    Only the *final* iteration is uploaded — intermediate retries never touch
    storage, since an ``ObjectStorageSink`` is spent (closed) after one write.
    """
    loop = build_agent_loop(provider, model=model, brief=brief, **kwargs)
    # raise_on_failure=False: AgentLoop reads pass/fail off the returned
    # PipelineResult (it checks `step.error`, not exceptions) to decide
    # whether to retry, so a failed step must come back as data, not a raise.
    result = loop.run(raise_on_failure=False)

    if store:
        sink = get_storage_sink()
        try:
            sink.write_run(result.final.run, result.final.manifest)
        finally:
            sink.close()

    return result
