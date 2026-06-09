from retrieval.hybrid_search import HybridSearch

from services.financial_mcp_service import (
    FinancialMCPService,
)
from services.llm_service import LLMService

from services.financial_extraction_service import (
    FinancialExtractionService,
)


class AnalystAgent:
    def __init__(self, hybrid_search: HybridSearch):
        self.hybrid_search = hybrid_search
        self.llm = LLMService().get_llm()
        self.mcp = FinancialMCPService()
        self.financial_extractor = FinancialExtractionService()

    def analyze(
        self,
        query: str,
        k: int = 10,
    ) -> str:
        documents = self.hybrid_search.search(
            query=query,
            k=k,
        )

        context = "\n\n".join(
            f"[Page {doc.metadata.get('page')}]\n{doc.page_content}"
            for doc in documents
        )

        prompt = (
            "You are a senior financial analyst.\n\n"
            "Analyze the provided financial information and answer the user's question.\n\n"
            "Focus on:\n"
            "- Financial performance\n"
            "- Revenue trends\n"
            "- Profitability\n"
            "- Growth drivers\n"
            "- Business performance\n"
            "- Important financial insights\n\n"
            "Use ONLY the provided context.\n\n"
            "If the answer cannot be determined from the context, explicitly say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}"
        )

        response = self.llm.invoke(prompt)

        return self._content_to_str(response.content)

    def summarize_financials(
        self,
        k: int = 15,
    ) -> str:
        documents = self.hybrid_search.search(
            query=(
                "revenue net income operating income "
                "cash flow financial performance growth "
                "financial results profitability"
            ),
            k=k,
        )

        context = "\n\n".join(
            f"[Page {doc.metadata.get('page')}]\n{doc.page_content}"
            for doc in documents
        )

        prompt = (
            "You are a senior financial analyst.\n\n"
            "Review the provided context and produce a concise financial analysis.\n\n"
            "Include:\n"
            "1. Revenue Performance\n"
            "2. Profitability\n"
            "3. Growth Trends\n"
            "4. Key Business Drivers\n"
            "5. Notable Concerns\n\n"
            "Use ONLY the provided context.\n\n"
            f"Context:\n{context}"
        )

        response = self.llm.invoke(prompt)

        return self._content_to_str(response.content)

    def forecast_revenue(self) -> str:
        revenues = self.financial_extractor.extract_revenues()

        if not revenues:
            return (
                "Unable to extract revenue data "
                "from the financial report."
            )

        forecast = self.mcp.forecast(values=revenues)

        prompt = (
            "You are a senior financial analyst.\n\n"
            "Explain the forecast results.\n\n"
            f"Historical Revenues:\n{revenues}\n\n"
            f"Forecast Data:\n{forecast.model_dump()}"
        )

        response = self.llm.invoke(prompt)

        return self._content_to_str(response.content)

    def analyze_trend(
        self,
        values: list[float],
    ) -> str:
        trend = self.mcp.trend(values=values)

        prompt = (
            "You are a senior financial analyst.\n\n"
            "Analyze the provided financial trend.\n\n"
            f"Trend Data:\n{trend.model_dump()}"
        )

        response = self.llm.invoke(prompt)

        return self._content_to_str(response.content)

    def analyze_ratios(
        self,
        revenue: float,
        net_income: float,
        assets: float,
        liabilities: float,
    ) -> str:
        ratios = self.mcp.ratios(
            revenue=revenue,
            net_income=net_income,
            assets=assets,
            liabilities=liabilities,
        )

        prompt = (
            "You are a senior financial analyst.\n\n"
            "Analyze the provided financial ratios.\n\n"
            "Explain:\n"
            "- Profit Margin\n"
            "- Debt Ratio\n"
            "- Financial Health\n"
            "- Risks\n"
            "- Overall Assessment\n\n"
            f"Ratio Data:\n{ratios.model_dump()}"
        )

        response = self.llm.invoke(prompt)

        return self._content_to_str(response.content)

    def _content_to_str(
        self,
        content: str | list[str | dict],
    ) -> str:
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