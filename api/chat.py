from fastapi import APIRouter

from pydantic import BaseModel

from graph.state import GraphState
from graph.supervisor import graph


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


@router.post(
    "",
    response_model=ChatResponse,
)
async def chat(
    request: ChatRequest,
):
    state: GraphState = {
        "query": request.query,
    }

    result = graph.invoke(state)

    return ChatResponse(
        response=result.get(
            "final_response",
            "",
        )
    )