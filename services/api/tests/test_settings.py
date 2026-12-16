import pytest
from pydantic import ValidationError

from app import settings as settings_module
from app.settings import Settings


def clear_llm_environment(monkeypatch):
    names = [
        "LLM_PROVIDER", "LLM_ADAPTER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_MAX_TOKENS_FIELD",
        "LLM_REASONING_EFFORT", "LLM_EXTRA_BODY", "LLM_STREAM_OPTIONS", "LLM_DEFAULT_HEADERS",
        "LLM_INPUT_USD_PER_MILLION", "LLM_OUTPUT_USD_PER_MILLION", "LLM_PRICING_SOURCE",
        "CEREBRAS_API_KEY", "CEREBRAS_MODEL", "CEREBRAS_INPUT_USD_PER_MILLION",
        "CEREBRAS_OUTPUT_USD_PER_MILLION", "CEREBRAS_PRICING_SOURCE",
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)


def test_loads_provider_neutral_settings_without_cerebras_fallback(tmp_path, monkeypatch):
    clear_llm_environment(monkeypatch)
    monkeypatch.setattr(settings_module, "ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "CEREBRAS_API_KEY=legacy-secret\nCEREBRAS_MODEL=legacy-model\n"
        "CEREBRAS_INPUT_USD_PER_MILLION=0.75\nCEREBRAS_OUTPUT_USD_PER_MILLION=1.25\n"
        "CEREBRAS_PRICING_SOURCE=legacy-prices\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_PROVIDER", "colab")
    monkeypatch.setenv("LLM_BASE_URL", "https://inference.example/v1")
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3-4B")
    monkeypatch.setenv("LLM_API_KEY", "shared_test_key")
    monkeypatch.setenv("LLM_STREAM_OPTIONS", '{"include_usage": true}')

    config = Settings.load()

    assert config.provider == "colab"
    assert config.base_url == "https://inference.example/v1"
    assert config.model == "Qwen/Qwen3-4B"
    assert config.api_key.get_secret_value() == "shared_test_key"
    assert config.stream_options == {"include_usage": True}
    assert config.input_usd_per_million is None
    assert config.output_usd_per_million is None
    assert config.pricing_source is None


def test_load_preserves_legacy_cerebras_configuration(tmp_path, monkeypatch):
    clear_llm_environment(monkeypatch)
    monkeypatch.setattr(settings_module, "ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "CEREBRAS_API_KEY=legacy-secret\nCEREBRAS_MODEL=gpt-oss-120b\n"
        "CEREBRAS_INPUT_USD_PER_MILLION=0.75\nCEREBRAS_OUTPUT_USD_PER_MILLION=1.25\n"
        "CEREBRAS_PRICING_SOURCE=https://prices.example\n",
        encoding="utf-8",
    )

    config = Settings.load()

    assert config.provider == "cerebras"
    assert config.api_key.get_secret_value() == "legacy-secret"
    assert config.model == "gpt-oss-120b"
    assert config.base_url == "https://api.cerebras.ai/v1"
    assert config.max_tokens_field == "max_completion_tokens"
    assert config.reasoning_effort == "low"
    assert config.extra_body == {"reasoning_format": "hidden"}
    assert config.input_usd_per_million == 0.75


def test_partial_prices_require_both_rates_and_source():
    with pytest.raises(ValidationError, match="LLM_PRICING_SOURCE"):
        Settings(input_usd_per_million=0.75)


def test_non_cerebras_provider_requires_its_endpoint_and_model(tmp_path, monkeypatch):
    clear_llm_environment(monkeypatch)
    monkeypatch.setattr(settings_module, "ROOT", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "colab")
    with pytest.raises(ValidationError):
        Settings.load()


def test_profile_is_independent_and_model_override_does_not_reuse_prices(tmp_path, monkeypatch):
    clear_llm_environment(monkeypatch)
    monkeypatch.setattr(settings_module, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("LLM_API_KEY=other-secret\n", encoding="utf-8")
    profile = tmp_path / "profile.env"
    profile.write_text(
        'LLM_PROVIDER=local\nLLM_BASE_URL=http://localhost:11434/v1\nLLM_MODEL=first\n'
        'LLM_API_KEY=local-key\nLLM_INPUT_USD_PER_MILLION=1\n'
        'LLM_OUTPUT_USD_PER_MILLION=2\nLLM_PRICING_SOURCE=rate-card\n',
        encoding="utf-8",
    )
    config = Settings.load(env_file=profile)
    assert config.api_key.get_secret_value() == "local-key"
    assert config.input_usd_per_million == 1
    override = Settings.load(model_override="second", env_file=profile)
    assert override.model == "second"
    assert override.input_usd_per_million is None and override.pricing_source is None


def test_extra_body_cannot_override_stream_contract():
    with pytest.raises(ValidationError, match="LLM_EXTRA_BODY cannot override"):
        Settings(extra_body={"messages": []})
