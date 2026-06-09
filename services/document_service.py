import fitz

from core.logger import logger


class DocumentService:
    @staticmethod
    def extract_pages(pdf_path: str) -> list[dict]:
        logger.info(f"Extracting pages from {pdf_path}")

        doc = fitz.open(pdf_path)

        pages = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            pages.append(
                {
                    "page": page_num + 1,
                    "text": page.get_text(),
                }
            )

        logger.info(f"Extracted {len(pages)} pages")

        return pages