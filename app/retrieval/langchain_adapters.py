"""LangChain interoperability adapters for the custom Self-Healing RAG core.

Provides lightweight wrappers so the repository's battle-tested custom
components (HybridRetriever, normalized document records, and the CRAG
self-healing loop) plug cleanly into LangChain Expression Language (LCEL)
pipelines without rewriting core retrieval or grading logic.
"""

from typing import Any, Dict, List, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import ConfigDict, Field

from app.retrieval.crag_types import Config
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore


def to_langchain_documents(
    records: Sequence[Dict[str, Any]],
) -> List[Document]:
    """Convert normalized loader/retriever records into LangChain Documents.

    Accepts dicts containing either ``"text"`` (loader/chunker shape) or
    ``"document"`` (HybridRetriever result shape), alongside ``"metadata"``.
    """
    documents: List[Document] = []
    for record in records:
        content = record.get("text")
        if content is None:
            content = record.get("document", "")
        metadata = dict(record.get("metadata") or {})
        if record.get("id") is not None and "_chunk_id" not in metadata:
            metadata["_chunk_id"] = record["id"]
        if record.get("rrf_score") is not None:
            metadata["rrf_score"] = record["rrf_score"]
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def from_langchain_documents(
    documents: Sequence[Document],
) -> List[Dict[str, Any]]:
    """Convert LangChain Documents back into the repo's normalized record shape."""
    return [
        {
            "text": doc.page_content,
            "metadata": dict(doc.metadata or {}),
        }
        for doc in documents
    ]


class HybridLangChainRetriever(BaseRetriever):
    """Expose ``HybridRetriever`` (Dense + BM25 + RRF) as a LangChain BaseRetriever."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hybrid_retriever: HybridRetriever = Field(...)
    dense_k: int = 5
    bm25_k: int = 5
    final_k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        results = self.hybrid_retriever.search(
            query=query,
            dense_k=self.dense_k,
            bm25_k=self.bm25_k,
            final_k=self.final_k,
        )
        return to_langchain_documents(results)


class SelfHealingCRAGRunnable(Runnable[str, Dict[str, Any]]):
    """Expose the full ``crag()`` self-healing pipeline as an LCEL Runnable."""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker: Reranker,
        cfg: Optional[Config] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ):
        self.vector_store = vector_store
        self.reranker = reranker
        self.cfg = cfg or Config()
        self.hybrid_retriever = hybrid_retriever or HybridRetriever(vector_store)

    def invoke(
        self,
        input: str,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        from query import crag

        return crag(
            question=input,
            vector_store=self.vector_store,
            reranker=self.reranker,
            cfg=self.cfg,
            hybrid_retriever=self.hybrid_retriever,
        )

