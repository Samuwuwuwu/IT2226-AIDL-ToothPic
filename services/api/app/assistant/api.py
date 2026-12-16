"""HTTP endpoints owned by the conversation assistant feature."""

import asyncio
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..agent.provider import ProviderError
from ..dental.reports import MAX_UPLOAD_BYTES, Report, ReportError, extract_report
from .runs import Runs
from .store import NotFound, SessionBusy

router = APIRouter(tags=["assistant"])


async def assistant(request: Request) -> Runs:
    return request.app.state.assistant


Assistant = Annotated[Runs, Depends(assistant)]


class UserMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=3000)


def problem(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def install(api: FastAPI) -> None:
    api.include_router(router, prefix="/api/v1")

    @api.exception_handler(NotFound)
    async def missing(_: Request, exc: NotFound) -> JSONResponse:
        return problem(404, "not_found", str(exc))

    @api.exception_handler(SessionBusy)
    async def busy(_: Request, exc: SessionBusy) -> JSONResponse:
        return problem(409, "session_busy", str(exc))

    @api.exception_handler(ProviderError)
    async def unavailable(_: Request, exc: ProviderError) -> JSONResponse:
        return problem(503, exc.code, str(exc))


@router.post("/sessions", status_code=201)
async def create_session(feature: Assistant) -> dict:
    return feature.store.create_session()


@router.get("/sessions")
async def list_sessions(feature: Assistant) -> list[dict]:
    return feature.store.list_sessions()


@router.get("/sessions/{session_id}")
async def get_session(session_id: str, feature: Assistant) -> dict:
    return feature.store.session(session_id)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str, feature: Assistant) -> Response:
    feature.store.delete_session(session_id)
    return Response(status_code=204)


@router.post("/sessions/{session_id}/messages", response_class=StreamingResponse)
async def send_message(session_id: str, body: UserMessage, feature: Assistant) -> StreamingResponse:
    live = feature.start(session_id, body.message)
    return StreamingResponse(live.stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no",
    })


@router.get("/runs/{run_id}")
async def get_run(run_id: str, feature: Assistant) -> dict:
    return feature.store.run(run_id)


@router.post("/runs/{run_id}/cancel", status_code=202)
async def cancel_run(run_id: str, feature: Assistant) -> dict:
    return {"cancellation_requested": feature.cancel(run_id)}


@router.post("/sessions/{session_id}/report", response_model=Report)
async def upload_report(session_id: str, request: Request, feature: Assistant):
    if request.headers.get("content-type", "").partition(";")[0].lower() != "application/pdf":
        return problem(415, "unsupported_format", "Choose a PDF report.")
    feature.store.session(session_id)
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_BYTES:
            return problem(413, "report_too_large", "Choose a PDF under 5 MB.")
    try:
        report = await asyncio.to_thread(extract_report, bytes(data), uuid4().hex[:12])
    except ReportError as exc:
        return problem(422, "report_unreadable", str(exc))
    feature.store.set_report(session_id, report)
    return report


@router.delete("/sessions/{session_id}/report", status_code=204)
async def remove_report(session_id: str, feature: Assistant) -> Response:
    feature.store.set_report(session_id, None)
    return Response(status_code=204)
