from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...dental.reports import Report
from ..provider import Message


class Screening(BaseModel):
    model_id: str
    predicted_condition: str
    uncalibrated_scores: dict[str, float] = Field(default_factory=dict)
    image_quality: str | None = None
    provenance: Literal["screening_model"] = "screening_model"


class PatientContext(BaseModel):
    report: Report | None = None
    screening: Screening | None = None


class Evidence(BaseModel):
    id: str
    source: str
    section: str
    text: str
    kind: Literal["knowledge", "report", "screening"]
    page: int | None = None
    rank: int | None = None
    score: float | None = None
    strategy: str | None = None
    authority: str | None = None
    reviewed: str | None = None


class ToolResult(BaseModel):
    status: Literal["ok", "empty", "unavailable", "error"]
    data: dict = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


ToolHandler = Callable[[ToolInput, PatientContext], Awaitable[ToolResult]]


class Tool:
    def __init__(self, name: str, description: str, inputs: type[ToolInput], handler: ToolHandler):
        self.name, self.description, self.inputs, self.handler = name, description, inputs, handler

    def schema(self) -> Message:
        return {"type": "function", "function": {"name": self.name,
                "description": self.description, "parameters": self.inputs.model_json_schema()}}
