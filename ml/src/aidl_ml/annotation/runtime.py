"""Shared local teacher runtime. Importing the package does not import PyTorch."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Protocol

from PIL import Image

from aidl_ml.annotation.filtering import Prediction
from aidl_ml.annotation.schemas import TeacherRun


class Teacher(Protocol):
    batch_size: int

    def render_prompt(self, query: str) -> str: ...
    def metadata(self, mode: str, queries: list[str]) -> TeacherRun: ...
    def predict(self, images: list[Image.Image], query: str) -> list[list[Prediction]]: ...


class LocalTeacher:
    def __init__(self, config: dict[str, Any]):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install the teacher's ML extra in a separate environment.") from exc
        self.torch = torch
        self.config = dict(config)
        self.model_id = str(config["model_id"])
        self.revision = str(config.get("revision", "main"))
        self.batch_size = int(config.get("batch_size", 1))
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        device = config.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Use cpu, cuda, cuda:N or auto")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        precision = config.get("precision", "float32")
        if precision == "auto":
            precision = "float16" if self.device.type == "cuda" else "float32"
        if precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"Unsupported precision: {precision}")
        if self.device.type == "cpu" and precision != "float32":
            raise ValueError("Use float32 for CPU inference")
        if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bfloat16")
        # Grounding DINO's position features can remain float32. Autocast
        # handles mixed operations while keeping model weights in float32.
        self.dtype = torch.float32
        self.compute_dtype = getattr(torch, precision)
        self.precision = precision
        self.config.update({
            "effective_device": str(self.device), "effective_precision": precision,
            "weight_precision": "float32",
            "precision_mode": "float32" if precision == "float32" else "cuda-autocast",
        })
        self.resolved_revision: str | None = None

    def load_options(self) -> dict[str, Any]:
        options = {
            "revision": self.revision, "local_files_only": bool(self.config.get("local_files_only", False)),
            "trust_remote_code": False,
        }
        if self.config.get("cache_dir"):
            options["cache_dir"] = self.config["cache_dir"]
        return options

    def prepare_inputs(self, inputs: Any) -> Any:
        return {
            key: value.to(device=self.device, dtype=self.dtype if value.is_floating_point() else value.dtype)
            for key, value in inputs.items()
        }

    def autocast_context(self) -> Any:
        if self.precision == "float32":
            return nullcontext()
        return self.torch.autocast(device_type="cuda", dtype=self.compute_dtype)

    def finish_loading(self) -> None:
        self.model.to(device=self.device, dtype=self.dtype).eval()
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None)

    def render_prompt(self, query: str) -> str:
        return query

    def metadata(self, mode: str, queries: list[str]) -> TeacherRun:
        return TeacherRun(
            self.model_id, self.revision, self.resolved_revision, mode,
            [self.render_prompt(q) for q in queries], dict(self.config),
        )

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def reset_peak_memory(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def memory_observation(self) -> dict[str, int] | None:
        if self.device.type != "cuda":
            return None
        return {
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device),
        }
