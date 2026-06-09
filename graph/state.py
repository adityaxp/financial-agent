from typing import TypedDict


class _GraphStateRequired(TypedDict):
    query: str


class GraphState(_GraphStateRequired, total=False):
    route: str

    rag_response: str
    risk_response: str
    analyst_response: str

    final_response: str