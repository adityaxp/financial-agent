from fastapi import APIRouter
from pydantic import BaseModel

from services.evaluation_service import (
    EvaluationService,
)


router = APIRouter(
    prefix="/evaluations",
    tags=["Evaluations"],
)

evaluation_service = (
    EvaluationService()
)


class EvaluationRequest(
    BaseModel
):
    question: str
    answer: str
    context: str


@router.post("/review")
async def review(
    request: EvaluationRequest,
):
    return {
        "review": evaluation_service.review(
            question=request.question,
            answer=request.answer,
            context=request.context,
        )
    }


@router.post("/improve")
async def improve(
    request: EvaluationRequest,
):
    return {
        "improved_answer":
            evaluation_service.improve(
                question=request.question,
                answer=request.answer,
                context=request.context,
            )
    }