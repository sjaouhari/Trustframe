"""Zero-cost test of the generate -> evaluate -> retry loop.

Uses MockProvider (no real generation call) and monkeypatches the judge's
`chat()` call (no real GMI Cloud call, no credits spent). Storage is skipped
(`store=False`) so this also never touches B2 — pure offline unit test.
"""
from __future__ import annotations

import json

from genblaze_core.models.asset import Asset
from genblaze_core.models.chat import ChatResponse
from genblaze_core.testing import MockProvider

import app.evaluator as evaluator_module
from app.pipeline import generate_and_store

BRIEF = "A red vintage bicycle leaning against a brick wall, golden-hour light."



# 1x1 transparent PNG as a data: URI — the evaluator uses this as-is (no
# fetch), keeping this test fully offline even though real assets normally
# carry a hosted URL the evaluator downloads and re-embeds itself.
_TINY_PNG_DATA_URI = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _mock_asset() -> Asset:
    return Asset(url=_TINY_PNG_DATA_URI, media_type="image/png", sha256="a" * 64)


def _judge_response(*, passed: bool, score: float, feedback: str) -> ChatResponse:
    """Build a fake ChatResponse shaped like a real GMI Cloud judge reply."""
    verdict = {"passed": passed, "score": score, "feedback": feedback, "issues": []}
    return ChatResponse(text=json.dumps(verdict), model="mock-judge")


def test_passes_on_first_attempt(monkeypatch) -> None:
    monkeypatch.setattr(
        evaluator_module,
        "chat",
        lambda *a, **kw: _judge_response(passed=True, score=0.92, feedback="Looks great."),
    )
    provider = MockProvider(name="mock", assets=[_mock_asset()])

    result = generate_and_store(
        provider, model="mock-model", brief=BRIEF, max_iterations=3, store=False
    )

    assert result.passed is True
    assert len(result.iterations) == 1
    assert provider.call_count == 1


def test_retries_with_judge_feedback(monkeypatch) -> None:
    responses = [
        _judge_response(passed=False, score=0.3, feedback="Bicycle should be red, not blue."),
        _judge_response(passed=True, score=0.85, feedback="Matches the brief now."),
    ]
    monkeypatch.setattr(evaluator_module, "chat", lambda *a, **kw: responses.pop(0))
    provider = MockProvider(name="mock", assets=[_mock_asset()])

    result = generate_and_store(
        provider, model="mock-model", brief=BRIEF, max_iterations=3, store=False
    )

    assert result.passed is True
    assert len(result.iterations) == 2
    # The retry prompt must carry the judge's feedback forward.
    second_prompt = provider.received_steps[1].prompt
    assert "Bicycle should be red, not blue." in second_prompt


def test_stops_at_max_iterations_when_never_passing(monkeypatch) -> None:
    monkeypatch.setattr(
        evaluator_module,
        "chat",
        lambda *a, **kw: _judge_response(passed=False, score=0.1, feedback="Still wrong."),
    )
    provider = MockProvider(name="mock", assets=[_mock_asset()])

    result = generate_and_store(
        provider, model="mock-model", brief=BRIEF, max_iterations=2, store=False
    )

    assert result.passed is False
    assert len(result.iterations) == 2
    assert provider.call_count == 2
