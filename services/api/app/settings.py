import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseModel):
    key: SecretStr = SecretStr("")
    model: str = Field(default="gpt-oss-120b", min_length=1)
    max_iterations: int = Field(default=5, ge=2, le=10)
    max_tool_calls: int = Field(default=6, ge=1, le=16)
    max_output_tokens: int = Field(default=1600, ge=256, le=4096)
    timeout_seconds: float = Field(default=45, gt=0, le=180)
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
    def check_pricing(self) -> "Settings":
        fields = (self.input_usd_per_million is not None,
                  self.output_usd_per_million is not None, bool(self.pricing_source))
        if any(fields) and not all(fields):
            raise ValueError("Configure both prices and their verified source to estimate cost.")
        return self

    @classmethod
    def load(cls) -> "Settings":
        env = {**dotenv_values(ROOT / ".env"), **os.environ}
        names = {
            "key": "CEREBRAS_API_KEY", "model": "CEREBRAS_MODEL",
            "input_usd_per_million": "CEREBRAS_INPUT_USD_PER_MILLION",
            "output_usd_per_million": "CEREBRAS_OUTPUT_USD_PER_MILLION",
            "pricing_source": "CEREBRAS_PRICING_SOURCE",
        }
        return cls.model_validate({
            field: value for field in cls.model_fields
            if (value := env.get(names.get(field, f"AGENT_{field.upper()}")))
        })
