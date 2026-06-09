from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval.chunkers.base_chunker import BaseChunker


class RecursiveChunker(BaseChunker):
    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, pages: list[dict]) -> list[Document]:
        documents: list[Document] = []

        for page in pages:
            page_documents = self.splitter.create_documents(
                texts=[page["text"]],
                metadatas=[
                    {
                        "page": page["page"],
                    }
                ],
            )

            documents.extend(page_documents)

        return documents