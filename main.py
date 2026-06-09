from fastapi import FastAPI

from api.chat import (
    router as chat_router,
)
from api.documents import (
    router as documents_router,
)
from api.agents import (
    router as agents_router,
)
from api.evaluations import (
    router as evaluations_router,
)


app = FastAPI(
    title="Financial Intelligence Agent",
    version="1.0.0",
)

app.include_router(
    chat_router
)

app.include_router(
    documents_router
)

app.include_router(
    agents_router
)

app.include_router(
    evaluations_router
)