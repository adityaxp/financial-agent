from retrieval.bm25_store import BM25Store
from retrieval.vector_store import ChromaVectorStore
from core.logger import logger


class HybridSearch:
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_store: BM25Store,
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    def search(
        self,
        query: str,
        k: int = 5,
        bm25_weight: float = 0.3,
        vector_weight: float = 0.7,
    ):
        logger.info(f"Hybrid Search Query: {query}")

        vector_results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k * 2,
        )

        bm25_scores = self.bm25_store.search(query)
        bm25_documents = self.bm25_store.get_documents()

        combined_scores = {}

        for doc, score in vector_results:
            doc_id = hash(doc.page_content)

            combined_scores[doc_id] = {
                "document": doc,
                "score": vector_weight * (1 / (1 + score)),
            }

        for index, bm25_score in enumerate(bm25_scores):
            doc = bm25_documents[index]

            doc_id = hash(doc.page_content)

            if doc_id not in combined_scores:
                combined_scores[doc_id] = {
                    "document": doc,
                    "score": 0,
                }

            combined_scores[doc_id]["score"] += (
                bm25_weight * bm25_score
            )

        results = sorted(
            combined_scores.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        return [
            result["document"]
            for result in results[:k]
        ]