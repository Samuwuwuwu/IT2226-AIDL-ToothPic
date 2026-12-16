import asyncio

from pydantic import Field

from ...dental.knowledge import KnowledgeIndex
from .contracts import Evidence, PatientContext, Tool, ToolInput, ToolResult


class SearchInput(ToolInput):
    query: str = Field(min_length=2, max_length=300, description="Short dental search query")


EDUCATION_CATEGORIES = {"education", "treatment", "report_education", "products"}


def knowledge_tool(index: KnowledgeIndex, k: int) -> Tool:
    async def search(arguments: SearchInput, _: PatientContext) -> ToolResult:
        hits = await asyncio.to_thread(index.search, arguments.query, k, EDUCATION_CATEGORIES)
        return ToolResult(status="ok" if hits else "empty", evidence=[
            Evidence(id=hit.chunk.id, kind="knowledge", source=hit.chunk.source,
                     section=hit.chunk.section, text=hit.excerpt(arguments.query),
                     rank=hit.rank, score=hit.score, strategy=index.strategy,
                     authority=hit.chunk.authority or None, reviewed=hit.chunk.reviewed or None)
            for hit in hits
        ])

    return Tool("search_oral_health_knowledge",
             "Search supplied educational materials for dental terms, treatments, report terms or "
             "home-care product categories. Provide a specific query. Returns citable excerpts. "
             "Use after reading a report if an extracted finding needs explanation.",
             SearchInput, search)
