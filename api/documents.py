from fastapi import APIRouter

from retrieval.vector_store import (
    ChromaVectorStore,
)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.get("/stats")
async def document_stats():
    vector_store = ChromaVectorStore()

    return {
        "document_count": vector_store.count(),
    }