import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parents[3]


def json_setting(env: dict[str, str | None], name: str) -> dict[str, Any]:
    raw = env.get(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must contain a JSON object.") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{name} must contain a JSON object.")
    return value


class Settings(BaseModel):
    provider: str = Field(default="cerebras", min_length=1)
    adapter: str = Field(default="openai_compatible", min_length=1)
    base_url: str = "https://api.cerebras.ai/v1"
    model: str = Field(default="gpt-oss-120b", min_length=1)
    api_key: SecretStr = SecretStr("")
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    stream_options: dict[str, Any] = Field(default_factory=dict)
    default_headers: dict[str, str] = Field(default_factory=dict)
    max_iterations: int = Field(default=5, ge=2, le=10)
    max_tool_calls: int = Field(default=6, ge=1, le=16)
    max_output_tokens: int = Field(default=1600, ge=256, le=4096)
    timeout_seconds: float = Field(default=45, gt=0, le=900)
    tool_timeout_seconds: float = Field(default=6, gt=0, le=30)
    history_messages: int = Field(default=10, ge=0, le=24)
    retrieval_strategy: Literal["lexical", "dense", "hybrid"] = "lexical"
    retrieval_k: int = Field(default=3, ge=1, le=6)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    knowledge_dir: Path = ROOT / "resources" / "knowledge"
    db_path: Path = ROOT / ".dev" / "toothpic.sqlite3"
    input_usd_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_usd_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    pricing_source: str | None = None

    @model_validator(mode="after")
    def check_configuration(self) -> "Settings":
        if not self.base_url.strip():
            raise ValueError("LLM_BASE_URL is required for an OpenAI-compatible provider.")
        reserved = {"model", "messages", "tools", "stream", "stream_options",
                    "max_tokens", "max_completion_tokens"}.intersection(self.extra_body)
        if reserved:
            raise ValueError(f"LLM_EXTRA_BODY cannot override: {', '.join(sorted(reserved))}.")
        fields = (self.input_usd_per_million is not None,
                  self.output_usd_per_million is not None, bool(self.pricing_source))
        if any(fields) and not all(fields):
            raise ValueError(
                "Configure both LLM prices and LLM_PRICING_SOURCE to estimate cost."
            )
        return self

    @classmethod
    def load(cls, model_override: str | None = None, env_file: Path | None = None) -> "Settings":
        env = {**dotenv_values(env_file or ROOT / ".env"), **os.environ}
        provider = (env.get("LLM_PROVIDER") or "cerebras").strip()
        is_cerebras = provider.casefold() == "cerebras"
        configured_model = env.get("LLM_MODEL") or (
            env.get("CEREBRAS_MODEL") if is_cerebras else None
        )
        if not configured_model and is_cerebras:
            configured_model = "gpt-oss-120b"
        model = model_override or configured_model
        base_url = env.get("LLM_BASE_URL") or ("https://api.cerebras.ai/v1" if is_cerebras else None)
        api_key = env.get("LLM_API_KEY") or (env.get("CEREBRAS_API_KEY") if is_cerebras else None)
        max_tokens_field = env.get("LLM_MAX_TOKENS_FIELD")
        if not max_tokens_field:
            max_tokens_field = "max_completion_tokens" if is_cerebras else "max_tokens"

        extra_body = json_setting(env, "LLM_EXTRA_BODY")
        reasoning_effort = env.get("LLM_REASONING_EFFORT") or None
        if is_cerebras and model == "gpt-oss-120b":
            reasoning_effort = reasoning_effort or "low"
            extra_body = {"reasoning_format": "hidden", **extra_body}

        values: dict[str, Any] = {
            "provider": provider,
            "adapter": env.get("LLM_ADAPTER") or "openai_compatible",
            "base_url": base_url,
            "model": model,
            "api_key": api_key or "",
            "max_tokens_field": max_tokens_field,
            "reasoning_effort": reasoning_effort,
            "extra_body": extra_body,
            "stream_options": json_setting(env, "LLM_STREAM_OPTIONS"),
            "default_headers": json_setting(env, "LLM_DEFAULT_HEADERS"),
        }
        names = {
            "input_usd_per_million": "LLM_INPUT_USD_PER_MILLION",
            "output_usd_per_million": "LLM_OUTPUT_USD_PER_MILLION",
            "pricing_source": "LLM_PRICING_SOURCE",
        }
        legacy_names = {
            "input_usd_per_million": "CEREBRAS_INPUT_USD_PER_MILLION",
            "output_usd_per_million": "CEREBRAS_OUTPUT_USD_PER_MILLION",
            "pricing_source": "CEREBRAS_PRICING_SOURCE",
        }
        for field in cls.model_fields:
            if field in values:
                continue
            # A model override may have different rates from the configured model.
            if model_override and model_override != configured_model and field in legacy_names:
                continue
            name = names.get(field, f"AGENT_{field.upper()}")
            value = env.get(name)
            if not value and is_cerebras and field in legacy_names:
                value = env.get(legacy_names[field])
            if value:
                values[field] = value
        return cls.model_validate(values)
