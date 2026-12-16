import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.agent.provider import Cerebras, ProviderError


def test_cerebras_stream_parses_tools_and_usage_without_reasoning():
    def handle(request):
        assert str(request.url) == "https://api.cerebras.ai/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["tool_choice"] == "auto" and payload["stream"] is True
        assert payload["max_completion_tokens"] == 1600
        assert payload["reasoning_format"] == "hidden"
        chunks = [
            {"delta": {"reasoning": "private", "tool_calls": [
                {"index": 0, "type": "function", "id": "call_1",
                 "function": {"name": "search", "arguments": '{"query":'}},
            ]}},
            {"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '"plaque"}'}},
            ]}, "finish_reason": "tool_calls"},
        ]
        base = {"id": "fixture", "created": 0, "object": "chat.completion.chunk", "model": "gpt-oss-120b"}
        events = [{**base, "choices": [{"index": 0, "finish_reason": None, **chunk}]} for chunk in chunks]
        events.append({**base, "choices": [], "usage": {
            "prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33,
        }})
        frames = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=frames)

    async def scenario():
        deltas = []

        async def on_delta(text):
            deltas.append(text)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport:
            client = AsyncOpenAI(api_key="fixture", base_url="https://api.cerebras.ai/v1", http_client=transport)
            response = await Cerebras("fixture", "gpt-oss-120b", 1600, 10, client).complete(
                [{"role": "user", "content": "Explain plaque"}],
                [{"type": "function", "function": {"name": "search"}}], on_delta,
            )
        assert response.calls[0].id == "call_1"
        assert response.calls[0].name == "search"
        assert json.loads(response.calls[0].arguments) == {"query": "plaque"}
        assert response.usage == {"prompt_tokens": 25, "completion_tokens": 8}
        assert response.text == "" and deltas == []

    asyncio.run(scenario())


@pytest.mark.parametrize(("status", "code"), [(401, "provider_auth"), (404, "provider_model"),
                                                (429, "provider_rate_limit")])
def test_cerebras_errors_are_mapped_without_leaking_provider_details(status, code):
    async def scenario():
        async def on_delta(_):
            pytest.fail("An HTTP failure cannot emit answer text")

        def handle(_):
            return httpx.Response(status, json={"error": {"message": "private fixture detail"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport:
            client = AsyncOpenAI(api_key="fixture", base_url="https://api.cerebras.ai/v1",
                                 http_client=transport, max_retries=0)
            with pytest.raises(ProviderError) as exc:
                await Cerebras("fixture", "gpt-oss-120b", 1600, 10, client).complete([], [], on_delta)
        assert exc.value.code == code
        assert "private fixture detail" not in str(exc.value)

    asyncio.run(scenario())
