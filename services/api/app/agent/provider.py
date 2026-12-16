from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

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


async def close_provider(provider: Provider) -> None:
    close = getattr(provider, "close", None)
    if close is not None:
        await close()


async def check_capabilities(provider: Provider) -> dict[str, bool]:
    """Check streamed chat and parsed function calls against the configured endpoint."""
    async def discard_delta(_text: str) -> None:
        return None

    tool_name = "capability_probe"
    completion = await provider.complete(
        [
            {"role": "system", "content": "Call the requested function. Do not answer in text."},
            {"role": "user", "content": "Call capability_probe now with value 1."},
        ],
        [{"type": "function", "function": {
            "name": tool_name,
            "description": "Return the supplied value.",
            "parameters": {"type": "object", "properties": {"value": {"type": "integer"}},
                           "required": ["value"], "additionalProperties": False},
        }}],
        discard_delta,
    )
    if not completion.calls or any(call.name != tool_name for call in completion.calls):
        raise ProviderError(
            "provider_tools_unsupported",
            "The endpoint streamed a response but did not return the requested function call. "
            "Check the model's tool support and the server's tool-call parser configuration.",
        )
    return {"streaming": True, "tools": True}
