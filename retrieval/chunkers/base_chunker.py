from abc import ABC, abstractmethod
from langchain_core.documents import Document


class BaseChunker(ABC):
    @abstractmethod
    def chunk(self, pages: list[dict]) -> list[Document]:
        """
        Convert extracted PDF pages into LangChain Documents.

        Args:
            pages: List of dictionaries in the format:
            [
                {
                    "page": 1,
                    "text": "Page content..."
                }
            ]

        Returns:
            List[Document]
        """
        pass