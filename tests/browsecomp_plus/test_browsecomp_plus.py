import base64
import importlib
import math
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from inspect_ai import eval
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import CORRECT, INCORRECT, SampleScore, Score
from inspect_ai.solver import Solver
from inspect_ai.tool import ToolCall
from pytest_inspect_evals.assertions import assert_eval_success
from pytest_inspect_evals.metrics import assert_agreeing_epochs_change_nothing

from browsecomp_plus import browsecomp_plus
from browsecomp_plus.browsecomp_plus import (
    EVAL_VERSION,
    browsecomp_plus_accuracy,
    browsecomp_plus_scorer,
    calibration_error,
    citation_coverage,
    citation_precision,
    citation_recall,
    extract_citations_from_response,
    oracle_solver,
    read_verdict,
    retrieval_recall,
    rms_calibration_error,
    search_calls,
    search_solver,
)
from browsecomp_plus.searcher import BaseSearcher
from browsecomp_plus.utils import (
    DEFAULT_CANARY,
    count_search_calls,
    decrypt,
    derive_key,
    extract_retrieved_docids_from_messages,
    record_to_sample,
)

MetricFn = Callable[[list[SampleScore]], float]


def _metric(metric: Any) -> MetricFn:
    return cast(MetricFn, metric)


GRADER_REPLY = (
    "extracted_final_answer: 4\n\n"
    "reasoning: The answer matches the correct answer.\n\n"
    "correct: yes\n\n"
    "confidence: 90%"
)


def encrypt(plaintext: str, password: str = DEFAULT_CANARY) -> str:
    data = plaintext.encode()
    key = derive_key(password, len(data))
    return base64.b64encode(bytes(a ^ b for a, b in zip(data, key, strict=True))).decode()


class FakeSearcher(BaseSearcher):
    def search(self, query: str, k: int = 5) -> list[dict]:
        return [{"docid": "1", "score": 1.0, "snippet": "4"}]

    def get_document(self, docid: str) -> dict | None:
        if docid == "1":
            return {"docid": "1", "text": "The answer is 4."}
        return None


def test_decrypt_known_answer() -> None:
    assert decrypt("cV0ZluDqWdtiWp3AtNhgsKVB1N0m", DEFAULT_CANARY) == "Queen Arwa University"


def test_record_to_sample() -> None:
    record = {
        "query_id": "769",
        "query": encrypt("Which university fits the criteria?"),
        "answer": encrypt("Queen Arwa University"),
        "evidence_docs": [
            {"docid": encrypt("5412"), "text": encrypt("evidence"), "url": ""},
            {"docid": encrypt("82002"), "text": encrypt("evidence"), "url": ""},
        ],
        "gold_docs": [
            {"docid": encrypt("5412"), "text": encrypt("gold"), "url": ""},
        ],
    }

    sample = record_to_sample(record)

    assert sample.id == "browsecomp_plus_769"
    assert sample.input == "Which university fits the criteria?"
    assert sample.target == "Queen Arwa University"
    assert sample.metadata is not None
    assert sample.metadata["query_id"] == "769"
    assert sample.metadata["evidence_docids"] == ["5412", "82002"]
    assert sample.metadata["gold_docids"] == ["5412"]


def test_load_samples_limits_and_decrypts(monkeypatch: pytest.MonkeyPatch) -> None:
    utils_module = importlib.import_module("browsecomp_plus.utils")
    record = {
        "query_id": "1",
        "query": encrypt("What is 2 + 2?"),
        "answer": encrypt("4"),
        "evidence_docs": [{"docid": encrypt("1"), "text": "", "url": ""}],
        "gold_docs": [{"docid": encrypt("1"), "text": "", "url": ""}],
    }
    monkeypatch.setattr(utils_module, "iter_query_records", lambda num_samples=None: iter([record]))

    samples = utils_module.load_samples(num_samples=1)

    assert len(samples) == 1
    assert samples[0].input == "What is 2 + 2?"
    assert samples[0].target == "4"
    assert samples[0].metadata == {
        "query_id": "1",
        "evidence_docids": ["1"],
        "gold_docids": ["1"],
    }


def test_load_samples_rejects_wrong_query_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    utils_module = importlib.import_module("browsecomp_plus.utils")
    monkeypatch.setattr(utils_module, "iter_query_records", lambda num_samples=None: iter([]))

    with pytest.raises(ValueError, match="Expected 830"):
        utils_module.load_samples()


def test_version_comes_from_eval_yaml() -> None:
    assert EVAL_VERSION == "1-A"


def test_calibration_error_matches_browse_comp() -> None:
    scores = [
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 90})),
        SampleScore(score=Score(value={"score": INCORRECT, "confidence": 80})),
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 70})),
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 60})),
    ]
    assert _metric(calibration_error())(scores) == pytest.approx(0.4)


def test_calibration_error_counts_zero_confidence() -> None:
    scores = [
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 0})),
        SampleScore(score=Score(value={"score": INCORRECT, "confidence": 0})),
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 100})),
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 100})),
    ]
    assert _metric(calibration_error())(scores) == pytest.approx(0.25)


def test_rms_calibration_error() -> None:
    scores = [
        SampleScore(score=Score(value={"score": CORRECT, "confidence": 90})),
        SampleScore(score=Score(value={"score": INCORRECT, "confidence": 10})),
    ]
    assert _metric(rms_calibration_error(bin_size=1))(scores) == pytest.approx(0.1)


def test_citation_extraction() -> None:
    text = "One source [20], two sources [21, 22], and a fullwidth one 【23】."
    assert extract_citations_from_response(text) == ["20", "21", "22", "23"]
    assert extract_citations_from_response("No citations here.") == []


def test_all_metrics_are_epoch_safe() -> None:
    scores = [
        Score(
            value={
                "score": CORRECT,
                "confidence": 90,
                "retrieval_recall": 1.0,
                "citation_precision": 1.0,
                "citation_recall": 1.0,
                "num_citations": 1,
                "search_calls": 2,
            }
        ),
        Score(
            value={
                "score": INCORRECT,
                "confidence": 10,
                "retrieval_recall": 0.0,
                "citation_precision": 0.0,
                "citation_recall": 0.0,
                "num_citations": 0,
                "search_calls": 1,
            }
        ),
    ]
    assert_agreeing_epochs_change_nothing(
        [
            browsecomp_plus_accuracy(),
            calibration_error(),
            rms_calibration_error(),
            retrieval_recall(),
            search_calls(),
            citation_coverage(),
            citation_precision(),
            citation_recall(),
        ],
        scores,
    )


def test_citation_metrics_ignore_uncited_responses() -> None:
    scores = [
        SampleScore(
            score=Score(
                value={
                    "num_citations": 2,
                    "citation_precision": 0.5,
                    "citation_recall": 1.0,
                }
            )
        ),
        SampleScore(
            score=Score(
                value={
                    "num_citations": 0,
                    "citation_precision": 0.0,
                    "citation_recall": 0.0,
                }
            )
        ),
    ]
    assert _metric(citation_coverage())(scores) == pytest.approx(0.5)
    assert _metric(citation_precision())(scores) == pytest.approx(0.5)
    assert _metric(citation_recall())(scores) == pytest.approx(1.0)


def test_retrieved_docids_from_messages() -> None:
    messages = [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(id="1", function="search", arguments={"query": "q"}),
                ToolCall(id="2", function="get_document", arguments={"docid": "9"}),
            ],
        ),
        ChatMessageTool(
            content='[{"docid": "1", "score": 1.0, "snippet": "x"}]',
            tool_call_id="1",
            function="search",
        ),
        ChatMessageTool(
            content='{"docid": "9", "text": "x"}',
            tool_call_id="2",
            function="get_document",
        ),
    ]

    assert extract_retrieved_docids_from_messages(messages) == ["1", "9"]
    assert count_search_calls(messages) == 1


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("correct: yes", CORRECT),
        ("**Correct:** yes", CORRECT),
        ("- correct: yes", CORRECT),
        ("correct: no", INCORRECT),
        ("reasoning: no match\n\ncorrect: no", INCORRECT),
    ],
)
def test_read_verdict(completion: str, expected: str) -> None:
    assert read_verdict(completion) == expected


@pytest.mark.asyncio
async def test_scorer_returns_retrieval_and_citation_metrics() -> None:
    grader = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", GRADER_REPLY)],
    )
    scorer = browsecomp_plus_scorer(grader)
    state = AsyncMock(
        input_text="What is 2 + 2?",
        output=AsyncMock(
            completion="Explanation: 2 + 2 is 4 [1].\nExact Answer: 4\nConfidence: 90%"
        ),
        metadata={"evidence_docids": ["1"], "gold_docids": ["1"]},
        messages=[],
    )

    score = await scorer(state, AsyncMock(text="4"))

    assert score is not None
    value = cast(dict[str, Any], score.value)
    assert value["score"] == CORRECT
    assert value["confidence"] == 90
    assert value["retrieval_recall"] == 0.0
    assert value["citation_precision"] == 1.0
    assert value["citation_recall"] == 1.0
    assert value["num_citations"] == 1
    assert score.answer == "4"


@pytest.mark.asyncio
async def test_scorer_leaves_missing_verdict_unscored() -> None:
    grader = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                "mockllm/model",
                "extracted_final_answer: 4\n\nreasoning: no verdict here\n\nconfidence: 90%",
            )
        ],
    )
    scorer = browsecomp_plus_scorer(grader)
    state = AsyncMock(
        input_text="What is 2 + 2?",
        output=AsyncMock(completion="Exact Answer: 4"),
        metadata={"evidence_docids": ["1"], "gold_docids": ["1"]},
        messages=[],
    )

    score = await scorer(state, AsyncMock(text="4"))

    assert score is not None
    assert isinstance(score.value, float)
    assert math.isnan(score.value)
    assert score.reason == "grader_failed"


def test_solver_factories() -> None:
    assert isinstance(search_solver(FakeSearcher()), Solver)
    assert isinstance(oracle_solver(FakeSearcher()), Solver)


def test_end_to_end_with_mock_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        importlib.import_module("browsecomp_plus.browsecomp_plus"),
        "load_samples",
        lambda num_samples=None: [
            Sample(id="sample-1", input="What is 2 + 2?", target="4"),
            Sample(id="sample-2", input="Largest planet?", target="Jupiter"),
        ],
    )
    grader = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content("mockllm/model", GRADER_REPLY),
            ModelOutput.from_content("mockllm/model", GRADER_REPLY),
        ],
    )

    [log] = eval(
        tasks=browsecomp_plus(searcher=FakeSearcher(), scorer_model=grader),
        model="mockllm/model",
    )

    assert_eval_success(log, expected_sample_count=2)
    assert log.samples is not None
    assert all(s.scores is not None for s in log.samples)
    # The solver must copy the agent transcript back into the task state, not
    # just the final completion, or scorers cannot see tool calls.
    assert all(len(s.messages) > 1 for s in log.samples)
    assert log.results is not None
    [result] = log.results.scores
    assert result.metrics["browsecomp_plus_accuracy"].value == pytest.approx(1.0)
