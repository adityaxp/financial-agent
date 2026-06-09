from core.config import settings
from core.logger import logger

from retrieval.bm25_store import BM25Store
from retrieval.chunkers.recursive_chunker import RecursiveChunker
from retrieval.hybrid_search import HybridSearch
from retrieval.ingest import IngestionPipeline
from retrieval.vector_store import ChromaVectorStore

from services.document_service import DocumentService


class RetrievalService:
    _instance: "RetrievalService | None" = None

    vector_store: ChromaVectorStore
    bm25_store: BM25Store
    hybrid_search: HybridSearch

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            logger.info(
                "Initializing Retrieval Service"
            )

            vector_store = ChromaVectorStore()
            bm25_store = BM25Store()

            bm25_exists = bm25_store.exists()
            vector_exists = vector_store.exists()

            needs_rebuild = (
                not bm25_exists
                or not vector_exists
                or bm25_exists != vector_exists
            )

            if needs_rebuild:
                logger.warning(
                    "Retrieval indexes missing or out of sync. Rebuilding..."
                )

                pipeline = IngestionPipeline(
                    document_service=DocumentService(),
                    chunker=RecursiveChunker(),
                )

                documents = pipeline.ingest(
                    settings.DOCUMENT_PATH
                )

                bm25_store.build(documents)
                bm25_store.save()

                if vector_exists:
                    vector_store.delete_collection()

                    vector_store = ChromaVectorStore()

                vector_store.add_documents(
                    documents
                )

            bm25_store.load()

            cls._instance.vector_store = vector_store
            cls._instance.bm25_store = bm25_store

            cls._instance.hybrid_search = HybridSearch(
                vector_store=vector_store,
                bm25_store=bm25_store,
            )

            logger.info(
                "Retrieval Service Ready"
            )

        return cls._instance