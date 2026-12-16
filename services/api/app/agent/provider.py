from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI

Message = dict[str, Any]
DeltaHandler = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    arguments: str

    def message(self) -> Message:
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": self.arguments}}


@dataclass(frozen=True)
class Completion:
    text: str = ""
    calls: list[Call] = field(default_factory=list)
    usage: dict[str, int] | None = None
    finish_reason: str = "stop"


class Provider(Protocol):
    async def complete(self, messages: list[Message], tools: list[Message],
                       on_delta: DeltaHandler) -> Completion: ...


class ProviderError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Cerebras:
    def __init__(self, key: str, model: str, tokens: int, timeout: float,
                 client: AsyncOpenAI | None = None):
        self.model = model
        self.tokens = tokens
        self.client = client or AsyncOpenAI(
            api_key=key, base_url="https://api.cerebras.ai/v1", timeout=timeout, max_retries=1,
        )

    async def close(self) -> None:
        await self.client.close()

    async def complete(self, messages: list[Message], tools: list[Message],
                       on_delta: DeltaHandler) -> Completion:
        text: list[str] = []
        calls: dict[int, Call] = {}
        usage = None
        finish = None
        tool_options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        model_options = {"reasoning_effort": "low", "extra_body": {"reasoning_format": "hidden"}}
        if self.model != "gpt-oss-120b":
            model_options = {}
        try:
            stream = await self.client.chat.completions.create(
                model=self.model, messages=messages, max_completion_tokens=self.tokens,
                stream=True, **tool_options, **model_options,
            )
            async with stream:
                async for event in stream:
                    if event.usage:
                        usage = {"prompt_tokens": event.usage.prompt_tokens,
                                 "completion_tokens": event.usage.completion_tokens}
                    for choice in event.choices:
                        finish = choice.finish_reason or finish
                        delta = choice.delta
                        if delta.content:
                            text.append(delta.content)
                            if not calls:
                                await on_delta(delta.content)
                        for part in delta.tool_calls or []:
                            previous = calls.get(part.index, Call("", "", ""))
                            function = part.function
                            calls[part.index] = Call(
                                previous.id + (part.id or ""),
                                previous.name + ((function.name or "") if function else ""),
                                previous.arguments + ((function.arguments or "") if function else ""),
                            )
        except APITimeoutError as exc:
            raise ProviderError("provider_timeout", "Cerebras timed out. Please retry.") from exc
        except APIStatusError as exc:
            code, message = {
                401: ("provider_auth", "Cerebras rejected the API key."),
                402: ("provider_billing", "Cerebras credits are unavailable."),
                403: ("provider_access", "Cerebras denied access to this model."),
                404: ("provider_model", "The configured Cerebras model is unavailable."),
                429: ("provider_rate_limit", "Cerebras rate limit reached. Try again shortly."),
            }.get(exc.status_code, ("provider_error", "Cerebras could not complete the request."))
            raise ProviderError(code, message) from exc
        except (APIConnectionError, APIError) as exc:
            raise ProviderError("provider_error", "Could not complete the Cerebras request.") from exc
        if not finish or (finish == "tool_calls" and not calls):
            raise ProviderError("provider_incomplete", "Cerebras returned an incomplete response.")
        ordered = [calls[index] for index in sorted(calls)]
        if any(not call.id for call in ordered) or len({c.id for c in ordered}) != len(ordered):
            raise ProviderError("provider_protocol", "Cerebras returned invalid tool call IDs.")
        return Completion("".join(text), ordered, usage, finish)
