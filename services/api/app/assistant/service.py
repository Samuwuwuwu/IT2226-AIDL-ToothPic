from contextlib import asynccontextmanager

from ..agent.provider import Cerebras, Provider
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
    key = config.key.get_secret_value().strip()
    cerebras = None
    if provider is None and key:
        cerebras = Cerebras(key, config.model, config.max_output_tokens, config.timeout_seconds)
    inference = provider or cerebras
    agent = Agent(inference, build_tools(index, config.retrieval_k), config) if inference else None
    runs = Runs(store, agent, config)
    try:
        yield runs
    finally:
        await runs.close()
        if cerebras:
            await cerebras.close()
