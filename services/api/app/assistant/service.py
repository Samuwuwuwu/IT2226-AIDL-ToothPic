from contextlib import asynccontextmanager

from ..agent.provider import Provider, close_provider
from ..agent.providers import create_provider
from ..agent.runtime import Agent
from ..agent.tools.registry import build_tools
from ..dental.knowledge import KnowledgeIndex, ingest
from ..settings import Settings
from .runs import Runs
from .store import Store


@asynccontextmanager
async def open_assistant(config: Settings, provider: Provider | None = None):
    index = KnowledgeIndex(ingest(config.knowledge_dir), config.retrieval_strategy,
                           config.embedding_model)
    store = Store(config.db_path)
    owned_provider = create_provider(config) if provider is None else None
    inference = provider or owned_provider
    agent = Agent(inference, build_tools(index, config.retrieval_k), config) if inference else None
    runs = Runs(store, agent, config)
    try:
        yield runs
    finally:
        await runs.close()
        if owned_provider:
            await close_provider(owned_provider)
