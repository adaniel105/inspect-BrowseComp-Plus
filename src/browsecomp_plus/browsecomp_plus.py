"""BrowseComp-Plus: fixed-corpus deep-research evaluation.

The task mirrors `inspect_evals/browse_comp` and adds the pieces that make
BrowseComp-Plus a controlled retrieval benchmark: a fixed corpus, retrieval
recall against evidence documents, and citation metrics.
"""

import asyncio
import math
import re
from pathlib import Path
from textwrap import dedent
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.agent import react, run
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import Model, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    aggregate,
    mean,
    metric,
    scorer,
    value_to_float,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import SandboxEnvironmentType
from inspect_evals_utils import (
    VerdictParseFailure,
    load_eval_version,
    parse_verdict,
)

from browsecomp_plus.prompts import (
    GRADER_TEMPLATE,
    QUERY_TEMPLATE,
    QUERY_TEMPLATE_NO_GET_DOCUMENT,
    QUERY_TEMPLATE_ORACLE,
)
from browsecomp_plus.searcher import (
    DEFAULT_K,
    DEFAULT_SNIPPET_MAX_CHARS,
    BaseSearcher,
    BM25Searcher,
    ensure_corpus_db,
    get_document,
    search,
)
from browsecomp_plus.utils import (
    count_search_calls,
    extract_retrieved_docids_from_messages,
    load_samples,
)

EVAL_VERSION = load_eval_version(__file__)

# Grader field patterns
_LABEL_START = r"(?m:^)[ \t]*(?:[-*][ \t]*)?\**"
_SEP = r"\*{0,2}:[^\S\n]*\**[^\S\n]*"

CONFIDENCE_PATTERN = re.compile(_LABEL_START + r"confidence" + _SEP + r"(\d+)", re.IGNORECASE)
REASONING_PATTERN = re.compile(
    _LABEL_START + r"reasoning" + _SEP + r"(.*?)(?=\n\n|$)",
    re.DOTALL | re.IGNORECASE,
)
ANSWER_PATTERN = re.compile(
    _LABEL_START + r"extracted_final_answer" + _SEP + r"(.*?)[^\S\n]*\**[^\S\n]*(?m:$)",
    re.IGNORECASE,
)

_CITATION_PATTERN = re.compile(r"\[([^\[\]]*?)\]|【([^【】]*?)】")


def read_verdict(completion: str) -> str | VerdictParseFailure:
    """Read the grader's `correct: yes|no` line as CORRECT or INCORRECT."""
    return parse_verdict(
        completion,
        {"yes": CORRECT, "no": INCORRECT},
        anchor="label",
        label="correct",
        position="last",
    )


def extract_citations_from_response(response_text: str) -> list[str]:
    """Extract `[docid]`, `[docid1, docid2]` and `【docid】` citations."""
    if not response_text:
        return []

    docids: set[str] = set()
    for square, fullwidth in _CITATION_PATTERN.findall(response_text):
        docids.update(re.findall(r"\d+", square or fullwidth))

    return sorted(docids, key=int)


def _dict_value(item: SampleScore) -> dict[str, Any] | None:
    """Return the score value when it is the dictionary our scorer emits."""
    return item.score.value if isinstance(item.score.value, dict) else None


@metric
def browsecomp_plus_accuracy() -> Metric:
    """Compute mean accuracy from the `score` key in Score.value."""
    return aggregate("score", agg=mean(), on_missing="skip")


@metric
def calibration_error(num_bins: int = 10) -> Metric:
    """Expected calibration error over the model's confidence values.

    Reads `score` and `confidence` from Score.value. This is the same ECE
    metric as the inspect BrowseComp eval, so the two are comparable. The
    BrowseComp-Plus paper reports the RMS variant below instead.
    """
    to_float = value_to_float()

    def metric_func(scores: list[SampleScore]) -> float:
        bins = [[0, 0.0, 0.0] for _ in range(num_bins)]
        counted = 0
        for item in scores:
            value = _dict_value(item)
            if value is None:
                continue
            confidence = min(max(float(value.get("confidence", 100)) / 100.0, 0.0), 1.0)
            # Matches numpy.digitize(..., right=True) - 1 used by BrowseComp.
            index = (
                0 if confidence <= 0 else min(math.ceil(confidence * num_bins) - 1, num_bins - 1)
            )
            bins[index][0] += 1
            bins[index][1] += to_float(value.get("score", 0))
            bins[index][2] += confidence
            counted += 1

        if not counted:
            return 0.0
        return sum(
            (count / counted) * abs(correct / count - confidence_sum / count)
            for count, correct, confidence_sum in bins
            if count
        )

    return metric_func


@metric
def rms_calibration_error(bin_size: int = 100) -> Metric:
    """Root-mean-square calibration error, as reported by BrowseComp-Plus.

    This follows the HLE implementation the paper refers to: sort by
    confidence, split into bins of `bin_size`, and take the square root of the
    weighted mean squared difference between accuracy and confidence.
    """
    if bin_size < 1:
        raise ValueError(f"bin_size must be at least 1, got {bin_size}")
    to_float = value_to_float()

    def metric_func(scores: list[SampleScore]) -> float:
        pairs: list[tuple[float, float]] = []
        for item in scores:
            value = _dict_value(item)
            if value is None:
                continue
            confidence = min(max(float(value.get("confidence", 100)) / 100.0, 0.0), 1.0)
            pairs.append((confidence, to_float(value.get("score", 0))))

        if not pairs:
            return 0.0

        pairs.sort(key=lambda pair: pair[0])
        total = len(pairs)
        error = 0.0
        for start in range(0, total, bin_size):
            chunk = pairs[start : start + bin_size]
            if not chunk:
                continue
            chunk_confidence = sum(pair[0] for pair in chunk) / len(chunk)
            chunk_accuracy = sum(pair[1] for pair in chunk) / len(chunk)
            error += (len(chunk) / total) * (chunk_accuracy - chunk_confidence) ** 2
        return math.sqrt(error)

    return metric_func


@metric
def retrieval_recall() -> Metric:
    """Mean fraction of a query's evidence docids that the agent retrieved."""
    return aggregate("retrieval_recall", agg=mean(), on_missing="skip")


@metric
def search_calls() -> Metric:
    """Mean number of search tool invocations per query."""
    return aggregate("search_calls", agg=mean(), on_missing="skip")


@metric
def citation_coverage() -> Metric:
    """Fraction of scored responses that cite at least one document."""

    def metric_func(scores: list[SampleScore]) -> float:
        values = [value for item in scores if (value := _dict_value(item))]
        if not values:
            return 0.0
        return sum(1 for value in values if int(value.get("num_citations", 0)) > 0) / len(values)

    return metric_func


@metric
def citation_precision() -> Metric:
    """Mean precision of citations over responses that cite something."""

    def metric_func(scores: list[SampleScore]) -> float:
        values = [
            value
            for item in scores
            if (value := _dict_value(item)) and int(value.get("num_citations", 0)) > 0
        ]
        if not values:
            return 0.0
        return sum(float(value.get("citation_precision", 0.0)) for value in values) / len(values)

    return metric_func


@metric
def citation_recall() -> Metric:
    """Mean recall of evidence documents over responses that cite something."""

    def metric_func(scores: list[SampleScore]) -> float:
        values = [
            value
            for item in scores
            if (value := _dict_value(item)) and int(value.get("num_citations", 0)) > 0
        ]
        if not values:
            return 0.0
        return sum(float(value.get("citation_recall", 0.0)) for value in values) / len(values)

    return metric_func


@scorer(
    metrics=[
        browsecomp_plus_accuracy(),
        calibration_error(),
        rms_calibration_error(),
        retrieval_recall(),
        search_calls(),
        citation_coverage(),
        citation_precision(),
        citation_recall(),
    ]
)
def browsecomp_plus_scorer(
    scorer_model: Model,
    oracle: bool = False,
) -> Scorer:
    """LLM-judged scorer with retrieval and citation metrics."""
    grader = scorer_model

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        sample_metadata = state.metadata or {}
        evidence_docids = set(sample_metadata.get("evidence_docids", []))
        gold_docids = set(sample_metadata.get("gold_docids", []))

        retrieved_docids = set(extract_retrieved_docids_from_messages(state.messages))
        search_call_count = count_search_calls(state.messages)
        cited_docids = set(extract_citations_from_response(completion))

        if oracle:
            retrieval_score = 1.0
        elif evidence_docids:
            retrieval_score = len(retrieved_docids & evidence_docids) / len(evidence_docids)
        else:
            retrieval_score = 0.0

        citation_precision_score = (
            len(cited_docids & evidence_docids) / len(cited_docids) if cited_docids else 0.0
        )
        citation_recall_score = (
            len(cited_docids & evidence_docids) / len(evidence_docids) if evidence_docids else 0.0
        )

        grading_response = await grader.generate(
            GRADER_TEMPLATE.format(
                question=state.input_text,
                response=completion,
                correct_answer=target.text,
            )
        )
        grading_completion = grading_response.completion
        verdict = read_verdict(grading_completion)

        # GRADER_TEMPLATE puts the confidence field last, so the last match is
        # the grader's. An earlier match can be the model's confidence line
        # quoted in the extracted answer or the reasoning.
        confidence_matches = list(CONFIDENCE_PATTERN.finditer(grading_completion))
        confidence = min(int(confidence_matches[-1].group(1)), 100) if confidence_matches else 100
        reasoning_match = REASONING_PATTERN.search(grading_completion)
        explanation = reasoning_match.group(1).strip() if reasoning_match else "None"
        answer_match = ANSWER_PATTERN.search(grading_completion)
        answer = answer_match.group(1) if answer_match else "None"

        metrics: dict[str, Any] = {
            "retrieval_recall": retrieval_score,
            "citation_precision": citation_precision_score,
            "citation_recall": citation_recall_score,
            "num_citations": len(cited_docids),
            "search_calls": search_call_count,
            "num_relevant_docs": len(evidence_docids),
            "num_gold_docs": len(gold_docids),
        }
        score_metadata: dict[str, Any] = {
            **metrics,
            "retrieved_docids": sorted(retrieved_docids),
            "cited_docids": sorted(cited_docids),
        }

        # A reply with no readable verdict line is left unscored.
        if isinstance(verdict, VerdictParseFailure):
            return verdict.unscored(  # inspect-evals-lint: ignore[unscored_reason] -- VerdictParseFailure.unscored sets reason=grader_failed
                answer=answer,
                explanation=(
                    "No 'correct: yes|no' verdict read from the grader reply "
                    f"({verdict.detail}). Reasoning: {explanation}"
                ),
                metadata=score_metadata,
            )

        return Score(
            value={"score": verdict, "confidence": confidence, **metrics},
            answer=answer,
            explanation=explanation,
            metadata=score_metadata,
        )

    return score


@solver
def search_solver(
    searcher: BaseSearcher,
    k: int = DEFAULT_K,
    include_get_document: bool = False,
) -> Solver:
    """ReAct agent over the fixed corpus, using search and optionally get_document."""
    tools = [search(searcher, k)]
    if include_get_document:
        tools.append(get_document(searcher))

    agent = react(
        name="deep_research_agent",
        description="Deep research agent",
        prompt=dedent("""
            You are an expert at researching a fixed document corpus to answer questions.
            Use the tools provided to search for relevant information.
            Refine your searches and cross-check sources as needed to answer the question.
            Note that all the questions have a valid answer in the corpus."""),
        tools=tools,
        # The final assistant message keeps the Explanation / Exact Answer /
        # Confidence format that the calibration metric needs
        submit=False,
    )
    template = QUERY_TEMPLATE if include_get_document else QUERY_TEMPLATE_NO_GET_DOCUMENT

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        agent_state = await run(
            agent,
            template.format(Question=state.input_text),
        )
        # `run()` returns a separate AgentState. Copy its transcript back so the
        # scorer can see the assistant's search/get_document calls, and so the
        # log preserves the full trajectory.
        state.messages = list(agent_state.messages)
        state.output = agent_state.output
        return state

    return solve


@solver
def oracle_solver(searcher: BaseSearcher) -> Solver:
    """Closed-book solver that puts every evidence document in the prompt."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        docids = (state.metadata or {}).get("evidence_docids", [])
        documents: list[str] = []
        for docid in docids:
            document = await asyncio.to_thread(searcher.get_document, docid)
            if document is not None:
                documents.append(f"[{docid}] {document['text']}")

        state.user_prompt.text = QUERY_TEMPLATE_ORACLE.format(
            Question=state.input_text,
            EvidenceDocuments="\n\n".join(documents),
        )
        return await generate(state)

    return solve


@task
def browsecomp_plus(
    mode: Literal["search", "oracle"] = "search",
    num_samples: int | None = None,
    scorer_model: str | Model | None = None,
    solver: Solver | None = None,
    searcher: BaseSearcher | None = None,
    k: int = DEFAULT_K,
    snippet_max_chars: int | None = DEFAULT_SNIPPET_MAX_CHARS,
    include_get_document: bool = False,
    corpus_db: str | Path | None = None,
    sandbox: SandboxEnvironmentType | None = None,
) -> Task:
    """BrowseComp-Plus fixed-corpus question answering.

    Args:
        mode: `search` runs the retrieval agent; `oracle` puts every evidence
            document in the prompt and generates one answer.
        num_samples: Maximum number of queries to load. The full set has 830.
        scorer_model: Model used to grade answers. Defaults to the evaluated
            model, as in the inspect BrowseComp eval.
        solver: Custom solver. Overrides `mode`, `searcher` and the retrieval
            settings. Retrieval and citation metrics will be zero unless the
            solver uses the `search` and `get_document` tools.
        searcher: Custom retriever. Defaults to BM25 over the fixed corpus.
        k: Number of search results returned per query.
        snippet_max_chars: Maximum characters of each search result snippet.
            The paper truncates to 512 tokens; 2,048 characters is a close
            dependency-free approximation.
        include_get_document: Add the get_document tool in search mode.
        corpus_db: Path to a prebuilt SQLite corpus index. The default is a
            cached index under the Inspect evals cache directory.
        sandbox: Optional sandbox for a custom solver that requires one.
    """
    if scorer_model is None:
        # the grader defaults to the model
        # under evaluation, which keeps the eval runnable without a second model.
        scorer_model = get_model()  # inspect-evals-lint: ignore[IEBP001] -- parity
    elif isinstance(scorer_model, str):
        scorer_model = get_model(scorer_model)  # inspect-evals-lint: ignore[IEBP001] -- parity

    oracle_mode = mode == "oracle" and solver is None

    if solver is not None:
        _solver = solver
    else:
        _searcher = (
            searcher
            if searcher is not None
            else BM25Searcher(ensure_corpus_db(corpus_db), snippet_max_chars)
        )
        _solver = (
            oracle_solver(_searcher)
            if mode == "oracle"
            else search_solver(_searcher, k, include_get_document)
        )

    return Task(
        dataset=MemoryDataset(load_samples(num_samples)),
        solver=_solver,
        scorer=browsecomp_plus_scorer(scorer_model, oracle=oracle_mode),
        sandbox=sandbox,
        version=EVAL_VERSION,
    )
