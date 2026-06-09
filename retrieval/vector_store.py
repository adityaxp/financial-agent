from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from core.config import settings
from core.logger import logger


class ChromaVectorStore:
    def __init__(
        self,
        collection_name: str = "financial_documents",
    ):
        persist_directory = (
            f"./storage/chroma-{settings.CHUNKING_STRATEGY}"
        )

        storage_path = Path(persist_directory)
        storage_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.embeddings = OpenAIEmbeddings(
            api_key=SecretStr(settings.OPENAI_API_KEY),
            base_url=settings.OPENAI_BASE_URL,
            model=settings.EMBEDDING_MODEL,
        )

        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory,
        )

        logger.info(
            f"Initialized Chroma Vector Store at {persist_directory}"
        )

    def add_documents(self, documents):
        logger.info(
            f"Adding {len(documents)} documents to vector store"
        )

        self.vector_store.add_documents(documents)

        logger.info("Documents added successfully")

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ):
        logger.info(f"Searching for: {query}")

        return self.vector_store.similarity_search(
            query=query,
            k=k,
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
    ):
        logger.info(
            f"Searching with scores for: {query}"
        )

        return self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
        )

    def delete_collection(self):
        logger.warning(
            f"Deleting collection: {self.vector_store._collection.name}"
        )

        self.vector_store.delete_collection()

        
    def count(self) -> int:
        return self.vector_store._collection.count()

    def exists(self) -> bool:
        return self.count() > 0