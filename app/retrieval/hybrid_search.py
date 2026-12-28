
"""Hybrid retrieval using Chroma dense search, BM25, and RRF."""

import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    """Convert text into lowercase word and number tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def _chunk_key(item):
    """Identify the same indexed chunk across retrieval methods."""
    if item.get("id"):
        return str(item["id"])

    metadata = item.get("metadata") or {}
    return (
        metadata.get("source", "unknown"),
        metadata.get("chunk_id"),
        item.get("document", ""),
    )


def reciprocal_rank_fusion(dense_results, bm25_results, k=60, top_k=10):
    """Combine ranked results using Reciprocal Rank Fusion.

    Both input lists must contain dictionaries with document, metadata,
    and optionally id fields. Each list is assumed to be ranked best first.
    """
    fused = {}

    for results in (dense_results, bm25_results):
        for rank, item in enumerate(results, start=1):
            key = _chunk_key(item)

            if key not in fused:
                fused[key] = {
                    **item,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                }

            fused[key]["rrf_score"] += 1.0 / (k + rank)

            if results is dense_results:
                fused[key]["dense_rank"] = rank
            else:
                fused[key]["bm25_rank"] = rank

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )[:top_k]


class HybridRetriever:
    """Combine an existing VectorStore with a BM25 index."""

    def __init__(self, vector_store, rrf_k=60):
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self.bm25 = None
        self.corpus = []
        self.refresh()

    def refresh(self):
        """Rebuild BM25 from the current Chroma collection."""
        stored = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )

        ids = stored.get("ids", [])
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []

        self.corpus = []

        for index, document in enumerate(documents):
            if not document or not document.strip():
                continue

            metadata = (
                metadatas[index]
                if index < len(metadatas) and metadatas[index]
                else {}
            )
            chunk_id = ids[index] if index < len(ids) else None

            self.corpus.append({
                "id": chunk_id,
                "document": document,
                "metadata": metadata,
            })

        tokenized_corpus = [
            tokenize(item["document"]) for item in self.corpus
        ]

        # BM25Okapi cannot build a useful index from an empty corpus.
        self.bm25 = (
            BM25Okapi(tokenized_corpus)
            if any(tokenized_corpus)
            else None
        )

    def search(self, query, dense_k=10, bm25_k=10, final_k=10):
        """Retrieve candidates through both methods and fuse their rankings."""
        if not self.corpus:
            return []

        dense_response = self.vector_store.search(
            query=query,
            top_k=dense_k,
        )

        dense_results = []
        documents = dense_response.get("documents", [[]])[0]
        metadatas = dense_response.get("metadatas", [[]])[0]
        ids = dense_response.get("ids", [[]])[0]

        for index, document in enumerate(documents):
            if not document:
                continue

            dense_results.append({
                "id": ids[index] if index < len(ids) else None,
                "document": document,
                "metadata": (
                    metadatas[index]
                    if index < len(metadatas) and metadatas[index]
                    else {}
                ),
            })

        bm25_results = []

        if self.bm25 is not None:
            query_tokens = tokenize(query)

            if query_tokens:
                scores = self.bm25.get_scores(query_tokens)

                ranked_indices = sorted(
                            (
                                index
                                for index, score in enumerate(scores)
                                if score > 0
                            ),
                            key=lambda index: scores[index],
                            reverse=True,
                        )[:bm25_k]

                bm25_results = [
                    self.corpus[index]
                    for index in ranked_indices
                ]

        return reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            k=self.rrf_k,
            top_k=final_k,
        )
