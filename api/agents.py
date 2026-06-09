from fastapi import APIRouter
from pydantic import BaseModel

from agents.rag_agent import RAGAgent
from agents.risk_agent import RiskAgent
from agents.analyst_agent import AnalystAgent

from services.retrieval_service import (
    RetrievalService,
)


router = APIRouter(
    prefix="/agents",
    tags=["Agents"],
)

retrieval = RetrievalService()

rag_agent = RAGAgent(
    retrieval.hybrid_search,
)

risk_agent = RiskAgent(
    retrieval.hybrid_search,
)

analyst_agent = AnalystAgent(
    retrieval.hybrid_search,
)


class QueryRequest(BaseModel):
    query: str


@router.post("/rag")
async def rag(
    request: QueryRequest,
):
    return {
        "response": rag_agent.answer(
            request.query
        )
    }


@router.post("/risk")
async def risk():
    return {
        "response": risk_agent.analyze()
    }


@router.post("/analyst")
async def analyst(
    request: QueryRequest,
):
    return {
        "response": analyst_agent.analyze(
            request.query
        )
    }