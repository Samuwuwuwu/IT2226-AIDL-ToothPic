"""Compose the ToothPic FastAPI application and its feature routers."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .agent.provider import Provider
from .assistant.api import install as install_assistant
from .assistant.service import open_assistant
from .dental.screening import router as screening_router
from .settings import Settings


def create_app(settings: Settings | None = None, provider: Provider | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        async with open_assistant(settings or Settings.load(), provider) as assistant:
            api.state.assistant = assistant
            yield

    api = FastAPI(title="ToothPic API", version="0.1.0", lifespan=lifespan)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @api.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "Check the request fields and try again.",
        }})

    @api.get("/api/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "aidl-api"}

    install_assistant(api)
    api.include_router(screening_router)
    return api


app = create_app()
