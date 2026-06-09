from retrieval.hybrid_search import HybridSearch
from services.llm_service import LLMService


class RAGAgent:
    def __init__(self, hybrid_search: HybridSearch):
        self.hybrid_search = hybrid_search
        self.llm = LLMService().get_llm()

    def answer(self, query: str, k: int = 5) -> str:
        documents = self.hybrid_search.search(query=query, k=k)

        context = "\n\n".join(
            f"[Page {doc.metadata.get('page')}]\n{doc.page_content}"
            for doc in documents
        )

        prompt = (
            "You are a financial analyst.\n\n"
            "Answer the user's question using ONLY the provided context.\n\n"
            "If the answer cannot be found in the context, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}"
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
