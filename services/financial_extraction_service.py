from services.llm_service import LLMService
from services.retrieval_service import RetrievalService
import ast


class FinancialExtractionService:
    def __init__(self):
        self.llm = LLMService().get_llm()
        self.retrieval = RetrievalService()

    def extract_revenues(self) -> list[float]:
        documents = self.retrieval.hybrid_search.search(
            query=(
                "net sales revenue total net sales "
                "2025 2024 2023"
            ),
            k=10,
        )

        context = "\n\n".join(
            doc.page_content
            for doc in documents
        )

        prompt = (
            "Extract Apple's annual revenue values from the context.\n\n"
            "Return ONLY a Python list of floats.\n\n"
            "Example:\n"
            "[383.3, 391.0, 416.1]\n\n"
            f"Context:\n{context}"
        )

        response = self.llm.invoke(prompt)

        content = response.content

        if not isinstance(content, str):
            content = str(content)

        try:
            revenues = ast.literal_eval(content)
        except Exception:
            revenues = []

        return [
            float(value)
            for value in revenues
        ]