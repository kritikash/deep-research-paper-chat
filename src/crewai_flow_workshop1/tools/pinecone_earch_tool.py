"""Pinecone vector search tool for querying the JJ innovation ideas index."""

import os
from typing import Type

from crewai.tools import BaseTool
from dotenv import load_dotenv
from pinecone import Pinecone, SearchQuery
from pydantic import BaseModel, Field, PrivateAttr


class PineconeSearchInput(BaseModel):
    """Input schema for the Pinecone innovation search tool."""

    query: str = Field(..., description="Natural-language search query")
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of results to return (1-10, default 5)",
    )


class PineconeSearchTool(BaseTool):
    name: str = "search_innovation_ideas"
    description: str = """
    Search the JJ innovation ideas database using semantic (meaning-based) search.

    When to use:
    - Finding innovation ideas related to a topic, technology, or business area
    - Answering questions about the innovation portfolio
    - Discovering ideas by region, status, AI category, or any other attribute

    Returns: All available metadata fields for each matching idea, including
    title, abstract, region, innovation type, AI category, status, creator, and more.

    Does NOT filter or select fields — all metadata is returned so you can
    interpret relevance based on the user's question.
    """
    args_schema: Type[BaseModel] = PineconeSearchInput

    _index: object = PrivateAttr()
    _namespace: str = PrivateAttr()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        load_dotenv()
        index_name = os.getenv("INDEX_NAME", "jj-innovation-ideas")
        self._namespace = os.getenv("NAMESPACE", "default")
        pc = Pinecone()
        self._index = pc.Index(index_name)

    def _run(self, query: str, top_k: int = 5) -> str:
        try:
            response = self._index.search_records(
                namespace=self._namespace,
                query=SearchQuery(inputs={"text": query}, top_k=top_k),
            )
            hits = response.result.hits
        except Exception as e:
            return f"Search failed: {e}. Check that PINECONE_API_KEY is set and the index exists."

        if not hits:
            return "No ideas found matching your query. Try broader or different search terms."

        lines = []
        for i, hit in enumerate(hits, 1):
            score = getattr(hit, "_score", None)
            score_str = f"{score:.4f}" if score is not None else "n/a"
            lines.append(f"--- Result {i} (score: {score_str}) ---")
            for key, value in hit.fields.items():
                lines.append(f"  {key}: {value}")
            lines.append("")

        return "\n".join(lines)
 