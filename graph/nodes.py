from graph.state import GraphState

from agents.rag_agent import RAGAgent
from agents.risk_agent import RiskAgent
from agents.analyst_agent import AnalystAgent

from services.retrieval_service import RetrievalService

from graph.state import GraphState

retrieval = RetrievalService()

rag_agent = RAGAgent(
    retrieval.hybrid_search
)

risk_agent = RiskAgent(
    retrieval.hybrid_search
)

analyst_agent = AnalystAgent(
    retrieval.hybrid_search
)

def router_node(
    state: GraphState,
):
    query = state["query"].lower()

    if any(
        keyword in query
        for keyword in [
            "risk",
            "cybersecurity",
            "threat",
            "exposure",
            "danger",
        ]
    ):
        route = "risk"

    elif any(
        keyword in query
        for keyword in [
            "forecast",
            "predict",
            "trend",
            "ratio",
            "profit margin",
            "debt ratio",
        ]
    ):
        route = "analyst"

    else:
        route = "rag"

    return {
        "route": route
    }


def rag_node(state: GraphState):
    response = rag_agent.answer(
        state["query"]
    )

    return {
        "rag_response": response
    }


def risk_node(state: GraphState):
    response = risk_agent.analyze()

    return {
        "risk_response": response
    }


def analyst_node(state: GraphState):
    query = state["query"].lower()

    if "forecast" in query or "predict" in query:
     response = analyst_agent.forecast_revenue()

    elif "trend" in query:
        response = analyst_agent.analyze_trend(
            [391, 394, 383, 401]
        )

    elif (
        "ratio" in query
        or "profit margin" in query
        or "debt ratio" in query
    ):
        response = analyst_agent.analyze_ratios(
            revenue=391000,
            net_income=97000,
            assets=364000,
            liabilities=308000,
        )

    else:
        response = analyst_agent.analyze(
            state["query"]
        )

    return {
        "analyst_response": response
    }