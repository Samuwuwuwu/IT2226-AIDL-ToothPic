"""Provider adapter registry; implementations keep the agent Provider contract."""

from collections.abc import Callable

from ...settings import Settings
from ..provider import Provider, ProviderError
from .openai_compatible import OpenAICompatibleProvider

ProviderFactory = Callable[[Settings], Provider]
_ADAPTERS: dict[str, ProviderFactory] = {
    "openai_compatible": OpenAICompatibleProvider,
}


def register_provider_adapter(name: str, factory: ProviderFactory) -> None:
    key = name.strip().casefold()
    if not key:
        raise ValueError("Provider adapter names cannot be empty.")
    if key in _ADAPTERS:
        raise ValueError(f"Provider adapter {key!r} is already registered.")
    _ADAPTERS[key] = factory


def create_provider(config: Settings) -> Provider | None:
    if not config.api_key.get_secret_value().strip():
        return None
    key = config.adapter.casefold()
    factory = _ADAPTERS.get(key)
    if factory is None:
        available = ", ".join(sorted(_ADAPTERS))
        raise ProviderError(
            "provider_adapter_unknown",
            f"LLM_ADAPTER {config.adapter!r} is not registered. Available adapters: {available}.",
        )
    return factory(config)
