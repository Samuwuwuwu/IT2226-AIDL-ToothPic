import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.agent.provider import ProviderError, check_capabilities
from app.agent.providers import create_provider, register_provider_adapter
from app.agent.providers.openai_compatible import OpenAICompatibleProvider
from app.settings import Settings


def stream_response(tool_call=True, tool_name="search"):
    if tool_call:
        chunks = [
            {"delta": {"tool_calls": [
                {"index": 0, "type": "function", "id": "call_1",
                 "function": {"name": tool_name, "arguments": '{"query":'}},
            ]}},
            {"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '"plaque"}'}},
            ]}, "finish_reason": "tool_calls"},
        ]
    else:
        chunks = [{"delta": {"content": "OK"}, "finish_reason": "stop"}]
    base = {"id": "fixture", "created": 0, "object": "chat.completion.chunk", "model": "fixture"}
    events = [{**base, "choices": [{"index": 0, "finish_reason": None, **chunk}]} for chunk in chunks]
    events.append({**base, "choices": [], "usage": {
        "prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33,
    }})
    frames = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=frames)


def test_openai_compatible_stream_parses_tools_and_usage_without_tool_choice():
    def handle(request):
        assert str(request.url) == "http://ollama.test/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["tools"] and payload["stream"] is True
        assert "tool_choice" not in payload
        assert payload["max_tokens"] == 1600
        return stream_response()

    async def scenario():
        deltas = []

        async def on_delta(text):
            deltas.append(text)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport:
            client = AsyncOpenAI(api_key="fixture", base_url="http://ollama.test/v1",
                                 http_client=transport, timeout=3)
            config = Settings(provider="ollama", base_url="http://ollama.test/v1",
                              api_key="fixture", model="qwen3:4b")
            response = await OpenAICompatibleProvider(config, client).complete(
                [{"role": "user", "content": "Explain plaque"}],
                [{"type": "function", "function": {"name": "search"}}], on_delta,
            )
        assert response.calls[0].id == "call_1"
        assert response.calls[0].name == "search"
        assert json.loads(response.calls[0].arguments) == {"query": "plaque"}
        assert response.usage == {"prompt_tokens": 25, "completion_tokens": 8}
        assert response.text == "" and deltas == []

    asyncio.run(scenario())


def test_provider_specific_request_options_are_forwarded():
    def handle(request):
        payload = json.loads(request.content)
        assert payload["max_completion_tokens"] == 1600
        assert payload["reasoning_effort"] == "low"
        assert payload["reasoning_format"] == "hidden"
        assert payload["stream_options"] == {"include_usage": True}
        assert request.headers["X-Provider-Token"] == "header-fixture"
        return stream_response(tool_call=False)

    async def scenario():
        async def on_delta(_text):
            return None

        config = Settings(provider="fixture", base_url="http://fixture.test/v1", api_key="key",
                          model="model-x", max_tokens_field="max_completion_tokens",
                          reasoning_effort="low", extra_body={"reasoning_format": "hidden"},
                          stream_options={"include_usage": True},
                          default_headers={"X-Provider-Token": "header-fixture"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport:
            client = AsyncOpenAI(api_key="key", base_url=config.base_url, http_client=transport,
                                 default_headers=config.default_headers)
            result = await OpenAICompatibleProvider(config, client).complete([], [], on_delta)
        assert result.text == "OK"
        assert result.usage == {"prompt_tokens": 25, "completion_tokens": 8}

    asyncio.run(scenario())


@pytest.mark.parametrize(("status", "code"), [(400, "provider_incompatible"),
                                                (401, "provider_auth"),
                                                (404, "provider_model"),
                                                (429, "provider_rate_limit")])
def test_endpoint_errors_are_actionable_without_leaking_provider_details(status, code):
    async def scenario():
        async def on_delta(_):
            pytest.fail("An HTTP failure cannot emit answer text")

        def handle(_):
            return httpx.Response(status, json={"error": {"message": "private fixture detail"}})

        config = Settings(provider="fixture", base_url="http://fixture.test/v1", api_key="fixture",
                          model="fixture")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport:
            client = AsyncOpenAI(api_key="fixture", base_url=config.base_url, http_client=transport,
                                 max_retries=0)
            with pytest.raises(ProviderError) as exc:
                await OpenAICompatibleProvider(config, client).complete([], [], on_delta)
        assert exc.value.code == code
        assert "private fixture detail" not in str(exc.value)
        if status == 400:
            assert "function tools" in str(exc.value)

    asyncio.run(scenario())


def test_capability_check_requires_streamed_function_calls():
    def handle(request):
        payload = json.loads(request.content)
        assert payload["stream"] and payload["tools"][0]["function"]["name"] == "capability_probe"
        return stream_response(tool_name="capability_probe")

    async def scenario():
        config = Settings(provider="fixture", base_url="http://fixture.test/v1", api_key="fixture",
                          model="fixture")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport:
            client = AsyncOpenAI(api_key="fixture", base_url=config.base_url, http_client=transport)
            provider = OpenAICompatibleProvider(config, client)
            assert await check_capabilities(provider) == {"streaming": True, "tools": True}

    asyncio.run(scenario())


def test_factory_is_disabled_without_server_side_key():
    assert create_provider(Settings()) is None


def test_factory_can_register_a_provider_specific_adapter():
    class FixtureProvider:
        async def complete(self, _messages, _tools, _on_delta):
            return None

    register_provider_adapter("fixture_native", lambda _config: FixtureProvider())
    instance = create_provider(Settings(provider="fixture", adapter="FIXTURE_NATIVE",
                                        base_url="http://fixture.test/v1", api_key="secret",
                                        model="fixture-model"))
    assert isinstance(instance, FixtureProvider)
