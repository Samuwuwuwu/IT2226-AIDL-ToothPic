from typing import Any

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI

from ...settings import Settings
from ..provider import Call, Completion, DeltaHandler, Message, ProviderError


class OpenAICompatibleProvider:
    """Streaming chat adapter for endpoints implementing OpenAI Chat Completions."""

    def __init__(self, config: Settings, client: AsyncOpenAI | None = None):
        self.provider = config.provider
        self.model = config.model
        self.max_output_tokens = config.max_output_tokens
        self.max_tokens_field = config.max_tokens_field
        self.reasoning_effort = config.reasoning_effort
        self.extra_body = config.extra_body
        self.stream_options = config.stream_options
        self.client = client or AsyncOpenAI(
            api_key=config.api_key.get_secret_value().strip(),
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=1,
            default_headers=config.default_headers,
        )

    async def close(self) -> None:
        await self.client.close()

    async def complete(self, messages: list[Message], tools: list[Message],
                       on_delta: DeltaHandler) -> Completion:
        text: list[str] = []
        calls: dict[int, Call] = {}
        usage = None
        finish = None
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            self.max_tokens_field: self.max_output_tokens,
            "stream": True,
        }
        if tools:
            # Some compatible servers, including Ollama, reject an explicit tool_choice.
            request["tools"] = tools
        if self.stream_options:
            request["stream_options"] = self.stream_options
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            request["extra_body"] = self.extra_body

        try:
            stream = await self.client.chat.completions.create(**request)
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
            raise ProviderError("provider_timeout", f"{self.provider} timed out. Please retry.") from exc
        except APIStatusError as exc:
            if exc.status_code in {400, 422, 501}:
                raise ProviderError(
                    "provider_incompatible",
                    "The configured endpoint rejected the chat request. It must support streaming "
                    "Chat Completions and function tools; check the model, token field, and "
                    "provider request options.",
                ) from exc
            code, message = {
                401: ("provider_auth", "The configured endpoint rejected LLM_API_KEY."),
                402: ("provider_billing", "The configured endpoint requires payment or has no credits."),
                403: ("provider_access", "The configured endpoint denied access to this model."),
                404: ("provider_model", "The endpoint or model was not found. Check LLM_BASE_URL and LLM_MODEL."),
                429: ("provider_rate_limit", "The configured endpoint rate limit was reached."),
            }.get(exc.status_code, ("provider_error", "The configured endpoint could not complete the request."))
            raise ProviderError(code, message) from exc
        except APIConnectionError as exc:
            raise ProviderError(
                "provider_unreachable", "Could not reach the configured LLM endpoint. Check LLM_BASE_URL."
            ) from exc
        except APIError as exc:
            raise ProviderError("provider_error", "The configured endpoint returned an API error.") from exc

        if not finish or (finish == "tool_calls" and not calls):
            raise ProviderError(
                "provider_incompatible",
                "The endpoint returned an incomplete stream. Check its OpenAI-compatible chat stream support.",
            )
        ordered = [calls[index] for index in sorted(calls)]
        if any(not call.id or not call.name for call in ordered) or len({c.id for c in ordered}) != len(ordered):
            raise ProviderError(
                "provider_protocol",
                "The endpoint returned invalid tool-call IDs or names. Check its function-tool response format.",
            )
        return Completion("".join(text), ordered, usage, finish)
