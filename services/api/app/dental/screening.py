"""Local photo screening adapter. The ML environment is separate from the API."""

import asyncio
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1/screening", tags=["screening"])
ROOT = Path(__file__).resolve().parents[4]
MAX_BYTES = 10 * 1024 * 1024
busy = asyncio.Lock()

FindingClass = Literal["caries", "calculus", "hypodontia", "mouth_ulcer",
                       "tooth_discoloration", "gingivitis", "plaque"]


class Finding(BaseModel):
    class_name: FindingClass
    confidence: float = Field(ge=0, le=1)
    box: tuple[float, float, float, float]


class ScreeningResult(BaseModel):
    findings: list[Finding]
    model_version: str
    checkpoint_sha256: str
    provenance: str


def paths():
    checkpoint = Path(os.getenv("TOOTHPIC_DETECTOR_CHECKPOINT",
        str(ROOT / "ml/checkpoints/toothpic_detector/best.pt")))
    default_python = ROOT / "ml/.venv/Scripts/python.exe" if os.name == "nt" else ROOT / "ml/.venv/bin/python"
    return checkpoint.resolve(), Path(os.getenv("TOOTHPIC_ML_PYTHON", str(default_python))).resolve()


def detector_available(checkpoint, python):
    return checkpoint.is_file() and checkpoint.with_suffix(".provenance.json").is_file() and python.is_file()


def error(status, code, message):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@router.get("/status")
async def status():
    checkpoint, python = paths()
    return {"available": detector_available(checkpoint, python)}


async def run_detector(content: bytes):
    checkpoint, python = paths()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "ml/src") + os.pathsep + env.get("PYTHONPATH", "")
    process = await asyncio.create_subprocess_exec(
        str(python), "-m", "aidl_ml.detection.worker", "--checkpoint", str(checkpoint),
        "--device", os.getenv("TOOTHPIC_DETECTOR_DEVICE", "cpu"),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, env=env, cwd=ROOT)
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(content), timeout=120)
    except (TimeoutError, asyncio.CancelledError):
        process.kill()
        await process.wait()
        raise
    if process.returncode == 2:
        raise ValueError("Invalid image")
    if process.returncode:
        raise RuntimeError("Detector failed")
    return ScreeningResult.model_validate(json.loads(stdout))


@router.post("", response_model=ScreeningResult)
async def screen(request: Request):
    checkpoint, python = paths()
    if not detector_available(checkpoint, python):
        return error(503, "screening_unavailable", "Photo screening is unavailable.")
    if request.headers.get("content-type", "").split(";")[0] not in {"image/jpeg", "image/png", "image/webp"}:
        return error(415, "unsupported_image", "Choose a JPEG, PNG or WebP image.")
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > MAX_BYTES:
            return error(413, "image_too_large", "Choose an image under 10 MB.")
    if not content:
        return error(422, "invalid_image", "Choose a valid image.")
    if busy.locked():
        return error(429, "screening_busy", "Screening is busy. Try again shortly.")
    async with busy:
        try:
            return await run_detector(bytes(content))
        except ValueError:
            return error(422, "invalid_image", "Choose a valid image.")
        except (RuntimeError, OSError, TimeoutError):
            return error(503, "screening_unavailable", "Photo screening is unavailable.")
