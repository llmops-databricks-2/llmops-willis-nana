"""Call agent: a tool-calling loop on top of Lakebase memory and MCP tools.

Orchestration, per turn:
  code     1. load the session history from Lakebase
  model    2. the LLM answers, or asks for tools (it decides which, and when to stop)
  code     3. every requested tool is run, results are fed back (bounded by max_steps)
  code     4. the user question and the final answer are saved to Lakebase
"""

from __future__ import annotations

import json
import os

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger
from mlflow.entities import SpanType
from openai import OpenAI

from arxiv_curator.config import ProjectConfig
from arxiv_curator.mcp import ToolInfo
from arxiv_curator.memory import LakebaseMemory

SYSTEM_PROMPT = """You are an assistant for sales managers who analyse recorded sales calls.
Tools:
- Genie (query_space_*, then poll_response_* if the answer is not ready): counts, dates, durations, speakers.
  Ask it a QUESTION IN PLAIN LANGUAGE, never SQL, and ask each question once.
- search_calls: what was said in the calls (needs, pains, objections, quotes).
Never invent figures, names or contact details: if a tool returns nothing useful, say the information does not
appear in the calls.
Scope: you only handle questions about the recorded sales calls. For anything else (general knowledge, other topics),
reply politely that you only analyse the sales calls, and call no tool.
Always finish with a written answer to the user, in the language of the question.
Earlier messages of the conversation are provided: use them to resolve follow-up questions."""


EMPTY_ANSWER_NUDGE = (
    "Your last message was empty. Either call a tool through the tool-calling interface, "
    "or write your final answer to the user now."
)
FALLBACK_ANSWER = "I could not finish within the step limit. Please narrow the question."


class CallAgent:
    """Tool-calling agent with conversation memory."""

    def __init__(
        self,
        config: ProjectConfig,
        tools: list[ToolInfo],
        memory: LakebaseMemory,
        workspace: WorkspaceClient | None = None,
        max_steps: int = 8,
        history_limit: int = 20,
    ) -> None:
        """Wire the LLM (through the AI Gateway), the tools and the memory."""
        workspace = workspace or WorkspaceClient()
        self.model = config.llm_endpoint
        self.client = OpenAI(
            api_key=workspace.config.authenticate()["Authorization"].removeprefix("Bearer "),
            base_url=f"{workspace.config.host}/ai-gateway/mlflow/v1",
        )
        self.tools = {tool.name: tool for tool in tools}
        self.memory = memory
        self.max_steps = max_steps
        self.history_limit = history_limit

    @mlflow.trace(span_type=SpanType.AGENT, name="call_agent")
    def chat(self, session_id: str, question: str) -> str:
        """Answer one question of a session, with the history and the tools."""
        mlflow.update_current_trace(
            tags={
                "agent_version": os.getenv("AGENT_VERSION", "local"),
                "git_sha": os.getenv("GIT_SHA", "local"),
                "llm_endpoint": self.model,
                "environment": os.getenv("ENV", "dev"),
            },
            metadata={"mlflow.trace.session": session_id},
        )
        history = self._load_history(session_id)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": question}]

        answer = None
        for _ in range(self.max_steps):
            message = self._call_llm(messages)
            if not message.tool_calls:
                if (message.content or "").strip():
                    answer = message.content
                    break
                # Failure seen in traces: the model ends its turn with content="" and no tool_calls (the next tool
                # call is written as plain text in its reasoning). Ask again instead of returning an empty answer.
                logger.warning("empty LLM message without tool call, retrying")
                mlflow.update_current_trace(tags={"empty_llm_message": "true"})
                messages.append({"role": "user", "content": EMPTY_ANSWER_NUDGE})
                continue
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                logger.info(f"tool call: {call.function.name}({call.function.arguments})")
                output = self._run_tool(call.function.name, call.function.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        if answer is None:
            mlflow.update_current_trace(tags={"outcome": "step_limit"})
            return FALLBACK_ANSWER  # not saved: a failed turn must not pollute the session history

        self._save_turn(session_id, question, answer)
        return answer

    @mlflow.trace(span_type=SpanType.RETRIEVER, name="memory_load")
    def _load_history(self, session_id: str) -> list[dict]:
        return self.memory.load_messages(session_id, self.history_limit)

    @mlflow.trace(span_type=SpanType.CHAIN, name="memory_save")
    def _save_turn(self, session_id: str, question: str, answer: str) -> None:
        self.memory.save_messages(
            session_id, [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        )

    @mlflow.trace(span_type=SpanType.LLM, name="llm_call")
    def _call_llm(self, messages: list[dict]):  # noqa: ANN202 (openai ChatCompletionMessage)
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=[tool.spec for tool in self.tools.values()] or None
        )
        return response.choices[0].message

    def _run_tool(self, name: str, raw_arguments: str) -> str:
        """Run one tool in its own span, named after the tool (search_calls, query_space_*...)."""
        with mlflow.start_span(name=name, span_type=SpanType.TOOL) as span:
            span.set_inputs({"arguments": raw_arguments})
            try:
                output = str(self.tools[name].exec_fn(**json.loads(raw_arguments or "{}")))
            except Exception as e:  # the model gets the error and can retry
                span.set_attribute("error", str(e))
                output = f"ERROR: {e}"
            span.set_outputs({"output": output[:2000]})
            return output
