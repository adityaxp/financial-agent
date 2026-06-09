from retrieval.hybrid_search import HybridSearch
from services.llm_service import LLMService


class RiskAgent:
    def __init__(self, hybrid_search: HybridSearch):
        self.hybrid_search = hybrid_search
        self.llm = LLMService().get_llm()

    def analyze(self, k: int = 10) -> str:
        documents = self.hybrid_search.search(
            query="risk factors business risks cybersecurity risks supply chain risks regulatory risks",
            k=k,
        )

        context = "\n\n".join(
            f"[Page {doc.metadata.get('page')}]\n{doc.page_content}"
            for doc in documents
        )

        prompt = (
            "You are a risk analysis expert.\n\n"
            "Review the provided context and identify the most important risks.\n\n"
            "Focus on:\n"
            "- Business risks\n"
            "- Supply chain risks\n"
            "- Regulatory risks\n"
            "- Cybersecurity risks\n"
            "- Financial risks\n\n"
            "Return:\n"
            "1. Risk Name\n"
            "2. Severity (Low, Medium, High)\n"
            "3. Brief Explanation\n\n"
            f"Context:\n{context}"
        )

        response = self.llm.invoke(prompt)

        return self._content_to_str(response.content)

    def _content_to_str(self, content: str | list[str | dict]) -> str:
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts: list[str] = []

            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(str(item.get("text", item)))
                else:
                    parts.append(str(item))

            return "\n".join(parts)

        return str(content)