import asyncio
import json
from copy import deepcopy

import pytest

from app.agent.provider import Call, Completion, ProviderError
from app.agent.runtime import Agent
from app.agent.tools.contracts import PatientContext, Tool, ToolInput
from app.agent.tools.registry import build_tools
from app.dental.knowledge import KnowledgeIndex, ingest
from app.settings import Settings


class ScriptedProvider:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    async def complete(self, messages, tools, on_delta):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        step = next(self.steps)
        response = step(messages) if callable(step) else step
        if response.text:
            await on_delta(response.text)
        return response


def search(identifier: str, query: str = "dental calculus") -> Call:
    return Call(identifier, "search_oral_health_knowledge", json.dumps({"query": query}))


def run(provider, *, settings=None, extra=(), events=None):
    settings = settings or Settings()
    tools = build_tools(KnowledgeIndex(ingest(settings.knowledge_dir)), settings.retrieval_k)
    agent = Agent(provider, [*tools, *extra], settings)
    return asyncio.run(agent.answer([{"role": "user", "content": "Explain my findings."}],
                                   PatientContext(), lambda kind, data: events.append((kind, data))
                                   if events is not None else None))


def test_multi_call_protocol_reuse_and_citations():
    def final(messages):
        evidence_id = json.loads(messages[-1]["content"])["evidence"][0]["id"]
        return Completion(text=f"An explanation [[{evidence_id}]] [[made-up]] [[{evidence_id}]].")

    script = ScriptedProvider(
        Completion(calls=[Call("a", "get_report_findings", "{}"), search("b")]),
        Completion(calls=[search("c")]), final,
    )
    events = []
    answer = run(script, events=events)
    replay = script.requests[-1][0]
    assert [message["tool_call_id"] for message in replay if message["role"] == "tool"] == ["a", "b", "c"]
    assert replay[2]["tool_calls"][0]["id"] == "a"
    assert json.loads(replay[3]["content"])["status"] == "unavailable"
    assert answer.text.count("[1]") == 2 and "made-up" not in answer.text
    assert len(answer.sources) == 1
    assert any(payload.get("reused") for _, payload in events)
    assert ("citation.rejected", {}) in events


def test_unknown_invalid_empty_and_tool_failure():
    async def fails(*_):
        raise RuntimeError("test failure details")

    script = ScriptedProvider(Completion(calls=[
        Call("a", "unknown", "{}"), Call("b", "get_report_findings", '{"extra":1}'),
        Call("c", "search_oral_health_knowledge", "{malformed"), search("d", "zxqqvvxyz"),
        Call("e", "failing", "{}"),
    ]), Completion(text="Unable to find evidence."))
    events = []
    run(script, extra=[Tool("failing", "test fixture", ToolInput, fails)], events=events)
    assert [data["code"] for kind, data in events if kind == "tool.failed"] == [
        "unknown_tool", "invalid_arguments", "invalid_arguments", "tool_failure",
    ]
    assert [data["result"]["status"] for kind, data in events if kind == "tool.completed"] == ["empty"]
    assert "test failure details" not in str(events)


def test_tool_call_and_iteration_limits():
    script = ScriptedProvider(Completion(calls=[search("a"), search("b")]), Completion(calls=[search("c")]))
    events = []
    with pytest.raises(ProviderError, match="limit"):
        run(script, settings=Settings(max_iterations=2, max_tool_calls=1), events=events)
    assert sum(kind == "tool.started" for kind, _ in events) == 1
    assert any(data.get("code") == "tool_budget" for _, data in events)
    assert script.requests[-1][1] == []


def test_tool_timeout_returns_structured_failure():
    async def slow(*_):
        await asyncio.sleep(1)

    script = ScriptedProvider(Completion(calls=[Call("a", "slow", "{}")]), Completion(text="Timed out."))
    events = []
    run(script, settings=Settings(tool_timeout_seconds=.01),
        extra=[Tool("slow", "test fixture", ToolInput, slow)], events=events)
    assert any(data.get("code") == "tool_timeout" for _, data in events)
