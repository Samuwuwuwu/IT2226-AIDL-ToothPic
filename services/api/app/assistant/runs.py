import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from time import monotonic

from ..agent.provider import ProviderError
from ..agent.runtime import PROMPT_VERSION, Agent
from ..agent.tools.contracts import PatientContext
from ..settings import Settings
from .store import Store, now

LOG = logging.getLogger(__name__)
END_EVENTS = {"response.completed", "run.failed", "run.cancelled"}


@dataclass
class LiveRun:
    id: str
    events: asyncio.Queue[dict] = field(default_factory=asyncio.Queue)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    async def stream(self) -> AsyncIterator[str]:
        try:
            while True:
                event = await self.events.get()
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                if event["type"] in END_EVENTS:
                    return
        finally:
            self.cancelled.set()


class Runs:
    def __init__(self, store: Store, agent: Agent | None, settings: Settings):
        self.store = store
        self.agent = agent
        self.settings = settings
        self.active: dict[str, LiveRun] = {}

    def start(self, session_id: str, text: str) -> LiveRun:
        if self.agent is None:
            raise ProviderError("provider_unconfigured", "Set LLM_API_KEY to send messages.")
        run_id, history, report = self.store.begin_run(session_id, text, {
            "provider": self.settings.provider, "adapter": self.settings.adapter,
            "model": self.settings.model,
            "prompt_version": PROMPT_VERSION,
            "retrieval": self.settings.retrieval_strategy, "retrieval_k": self.settings.retrieval_k,
            "embedding_model": (self.settings.embedding_model
                                if self.settings.retrieval_strategy != "lexical" else None),
        }, self.settings.history_messages)
        live = LiveRun(run_id)
        self.active[run_id] = live
        live.task = asyncio.create_task(self._run(live, session_id, history, PatientContext(report=report)))
        return live

    def cancel(self, run_id: str) -> bool:
        live = self.active.get(run_id)
        if not live:
            self.store.run(run_id)  # Distinguish a finished run from an unknown ID.
            return False
        live.cancelled.set()
        return True

    async def close(self) -> None:
        runs = list(self.active.values())
        for live in runs:
            live.cancelled.set()
        await asyncio.gather(*(live.task for live in runs if live.task), return_exceptions=True)

    async def _run(self, live: LiveRun, session_id: str, history: list, context: PatientContext) -> None:
        started = monotonic()
        usage = []

        def envelope(kind: str, payload: dict) -> dict:
            return {"run_id": live.id, "timestamp": now(), "type": kind, "payload": payload}

        def emit(kind: str, payload: dict) -> None:
            if kind == "provider.call":
                usage.append(payload["usage"])
            event = envelope(kind, payload)
            if kind not in {"response.delta", "response.reset"}:
                self.store.record(event)
            live.events.put_nowait(event)

        answer = error = None
        status = "failed"
        kind = "run.failed"
        cancelling = asyncio.create_task(live.cancelled.wait())
        execution = None
        try:
            emit("run.started", {})
            assert self.agent is not None
            execution = asyncio.create_task(self.agent.answer(history, context, emit))
            finished, _ = await asyncio.wait({cancelling, execution}, return_when=asyncio.FIRST_COMPLETED)
            if cancelling in finished:
                status, kind = "cancelled", "run.cancelled"
            else:
                answer = execution.result()
                status, kind = "completed", "response.completed"
        except TimeoutError:
            error = {"code": "run_timeout", "message": "The run timed out. Please retry."}
        except ProviderError as exc:
            error = {"code": exc.code, "message": str(exc)}
        except asyncio.CancelledError:
            status, kind = "cancelled", "run.cancelled"
        except Exception as exc:  # noqa: BLE001 - record a terminal state for unexpected failures.
            LOG.error("Run %s failed (%s)", live.id, type(exc).__name__)
            error = {"code": "run_error", "message": "The run failed. Please retry."}
        finally:
            pending = [task for task in (execution, cancelling) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            metrics = run_metrics(usage, round((monotonic() - started) * 1000), self.settings)
            event = envelope(kind, error or {})
            try:
                message = self.store.finish_run(session_id, status, event, metrics, error, answer)
                event["payload"] = {**event["payload"], "message_record": message, "metrics": metrics}
            except sqlite3.Error as exc:
                LOG.error("Run %s could not be saved (%s)", live.id, type(exc).__name__)
                event = envelope("run.failed", {"code": "storage_error", "message": "Could not save the run."})
            self.active.pop(live.id, None)
            live.events.put_nowait(event)


def run_metrics(usage: list[dict | None], duration: int, settings: Settings) -> dict:
    measured = [entry for entry in usage if entry is not None]
    prompt = sum(entry["prompt_tokens"] for entry in measured) if measured else None
    completion = sum(entry["completion_tokens"] for entry in measured) if measured else None
    complete = bool(measured and len(measured) == len(usage))
    cost = None
    if (complete and prompt is not None and completion is not None
            and settings.input_usd_per_million is not None and settings.output_usd_per_million is not None):
        cost = (prompt * settings.input_usd_per_million
                + completion * settings.output_usd_per_million) / 1_000_000
    return {"duration_ms": duration, "prompt_tokens": prompt, "completion_tokens": completion,
            "usage_complete": complete, "estimated_cost_usd": cost,
            "pricing_source": settings.pricing_source if cost is not None else None}
