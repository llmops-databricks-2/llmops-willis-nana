"""Evaluation of the call agent: reviewed dataset, one code check, one domain-specific judge."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import mlflow
from mlflow.entities import SpanType, Trace
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import scorer

from arxiv_curator.agent import CallAgent


def load_eval_dataset(path: str | Path) -> list[dict]:
    """Read the reviewed cases (JSONL: inputs, expectations, tags); only `reviewed` cases are kept."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [row for row in rows if row.get("tags", {}).get("review_status") == "reviewed"]


# --- code check -------------------------------------------------------------------------------------------------
@scorer
def uses_expected_tool(trace: Trace, expectations: dict) -> bool:
    """Check that the agent routed the question to the right tool.

    `expected_tool` is a tool-name prefix (`query_space` = Genie, `search_calls`),
    `none` (no tool allowed) or `any` (no constraint on routing).
    """
    expected = expectations.get("expected_tool", "any")
    called = [s.name for s in trace.search_spans(span_type=SpanType.TOOL)]
    if expected == "any":
        return True
    if expected == "none":
        return not called
    return any(name.startswith(expected) for name in called)


@scorer
def non_empty_answer(outputs: str) -> bool:
    """Regression check: the agent never returns an empty answer (failure of 2026-11-29, docs/failure_empty_answer.md)."""
    return bool(str(outputs or "").strip())


# --- domain-specific judge --------------------------------------------------------------------------------------
sales_call_judge = make_judge(
    name="sales_call_answer",
    instructions=(
        "You review the answer of an assistant that helps a sales manager analyse recorded sales calls.\n"
        "Question: {{ inputs }}\n"
        "Answer: {{ outputs }}\n"
        "Reference points, reviewed by a human: {{ expectations }}\n\n"
        "Return 'yes' only if ALL of the following hold:\n"
        "1. Every item of expected_facts is conveyed by the answer, in substance (wording may differ). "
        "For out-of-scope or missing-information cases, the facts describe the expected behaviour.\n"
        "2. The answer states no figure, name, quote or fact that contradicts the reference points "
        "or looks invented.\n"
        "3. The answer is written in the language of the question.\n"
        "Otherwise return 'no', and name the failed criterion in the rationale."
    ),
    feedback_value_type=bool,
    model="databricks:/course_ops.gateway.chat",
)


def make_predict_fn(agent: CallAgent):  # noqa: ANN201
    """Wrap the agent for `mlflow.genai.evaluate`: every case is a fresh session (no memory leaks between cases)."""

    def predict_fn(question: str) -> str:
        return agent.chat(f"eval-{uuid.uuid4().hex[:8]}", question)

    return predict_fn


def evaluate_agent(agent: CallAgent, dataset_path: str | Path):  # noqa: ANN201
    """Run the dataset through the agent and score it with the code check and the judge."""
    return mlflow.genai.evaluate(
        data=load_eval_dataset(dataset_path),
        predict_fn=make_predict_fn(agent),
        scorers=[non_empty_answer, uses_expected_tool, sales_call_judge],
    )
