from ...dental.knowledge import KnowledgeIndex
from .contracts import Tool
from .knowledge import knowledge_tool
from .reports import report_tool


def build_tools(index: KnowledgeIndex, k: int) -> list[Tool]:
    return [knowledge_tool(index, k), report_tool()]
