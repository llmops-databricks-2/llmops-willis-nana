"""Regression tests of the call agent, offline: the LLM, the tools and the memory are faked."""

from types import SimpleNamespace

from arxiv_curator.agent import EMPTY_ANSWER_NUDGE, FALLBACK_ANSWER, CallAgent
from arxiv_curator.mcp import ToolInfo


def _message(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
    ns = SimpleNamespace(content=content, tool_calls=tool_calls)
    ns.model_dump = lambda exclude_none=True: {
        "role": "assistant",
        "content": content,
        **({"tool_calls": [c.dump for c in tool_calls]} if tool_calls else {}),
    }
    return ns


def _tool_call() -> SimpleNamespace:
    function = SimpleNamespace(name="search_calls", arguments='{"query": "problème"}')
    return SimpleNamespace(
        id="call_1",
        function=function,
        dump={
            "id": "call_1",
            "type": "function",
            "function": {"name": "search_calls", "arguments": function.arguments},
        },
    )


class FakeMemory:
    """In-memory stand-in for LakebaseMemory."""

    def __init__(self) -> None:
        self.saved: list = []

    def load_messages(self, session_id: str, limit: int) -> list:
        """Return an empty history."""
        return []

    def save_messages(self, session_id: str, messages: list) -> None:
        """Record what the agent saves."""
        self.saved.append(messages)


def _agent(replies: list, memory: FakeMemory, max_steps: int = 8) -> tuple[CallAgent, list]:
    """Build an agent whose LLM plays `replies`; returns the agent and the list of prompts it received."""
    agent = CallAgent.__new__(CallAgent)
    agent.model = "fake"
    agent.memory = memory
    agent.max_steps = max_steps
    agent.history_limit = 20
    agent.tools = {
        "search_calls": ToolInfo(name="search_calls", spec={}, exec_fn=lambda **_: "[excerpt]"),
    }
    prompts: list = []
    queue = iter(replies)

    def fake_llm(messages: list) -> SimpleNamespace:
        prompts.append(list(messages))
        return next(queue)

    agent._call_llm = fake_llm
    return agent, prompts


def test_empty_message_after_tool_is_retried_not_returned() -> None:
    """Failure of 2026-11-29: content='' without tool_calls after a tool result used to be returned as the answer."""
    memory = FakeMemory()
    agent, prompts = _agent([_message(tool_calls=[_tool_call()]), _message(""), _message("Réponse finale")], memory)

    answer = agent.chat("s1", "Quel est le principal problème du prospect ?")

    assert answer == "Réponse finale"
    assert prompts[-1][-1] == {"role": "user", "content": EMPTY_ANSWER_NUDGE}
    assert memory.saved[0][-1] == {"role": "assistant", "content": "Réponse finale"}


def test_never_saves_a_failed_turn() -> None:
    """A turn that ends on the step-limit fallback must not reach the session history."""
    memory = FakeMemory()
    agent, _ = _agent([_message("")] * 3, memory, max_steps=3)

    assert agent.chat("s1", "question") == FALLBACK_ANSWER
    assert memory.saved == []
