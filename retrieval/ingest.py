from core.logger import logger
from retrieval.chunkers.base_chunker import BaseChunker
from services.document_service import DocumentService


class IngestionPipeline:
    def __init__(
        self,
        document_service: DocumentService,
        chunker: BaseChunker,
    ):
        self.document_service = document_service
        self.chunker = chunker

    def ingest(self, pdf_path: str, max_pages: int | None = None):
        logger.info(f"Ingesting document: {pdf_path}")

        pages = self.document_service.extract_pages(pdf_path)
        if max_pages is not None:
            pages = pages[:max_pages]
            logger.info(f"Limited ingestion to first {len(pages)} pages")

        logger.info(f"Extracted {len(pages)} pages")

        chunks = self.chunker.chunk(pages)

        logger.info(f"Generated {len(chunks)} chunks")

        return chunks