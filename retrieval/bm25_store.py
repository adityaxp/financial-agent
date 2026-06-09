import pickle
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from core.config import settings
from core.logger import logger


class BM25Store:
    def __init__(self):
        self.storage_path = Path(
            f"./storage/bm25-{settings.CHUNKING_STRATEGY}.pkl"
        )

        self.bm25: BM25Okapi | None = None
        self.documents: list[Document] | None = None

    def build(self, documents: list[Document]) -> None:
        logger.info(
            f"Building BM25 index from {len(documents)} documents"
        )

        tokenized_docs = [
            doc.page_content.lower().split()
            for doc in documents
        ]

        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = documents

    def save(self) -> None:
        if self.bm25 is None or self.documents is None:
            raise RuntimeError("BM25 index not built. Call build() before save().")

        payload = {
            "bm25": self.bm25,
            "documents": self.documents,
        }

        with open(self.storage_path, "wb") as f:
            pickle.dump(payload, f)

        logger.info(
            f"Saved BM25 index to {self.storage_path}"
        )

    def load(self) -> None:
        if not self.exists():
            raise FileNotFoundError(
                f"BM25 index not found: {self.storage_path}"
            )

        with open(self.storage_path, "rb") as f:
            payload = pickle.load(f)

        self.bm25 = payload["bm25"]
        self.documents = payload["documents"]

        logger.info(
            f"Loaded BM25 index from {self.storage_path}"
        )

    def exists(self) -> bool:
        return self.storage_path.exists()

    def get_documents(self) -> list[Document]:
        if self.documents is None:
            raise RuntimeError(
                "BM25 documents not loaded. Call build() or load() first."
            )
        return self.documents

    def search(self, query: str):
        if self.bm25 is None:
            raise RuntimeError(
                "BM25 index not loaded. Call build() or load() first."
            )

        return self.bm25.get_scores(query.lower().split())
