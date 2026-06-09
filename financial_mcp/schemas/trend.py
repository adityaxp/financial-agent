from pydantic import BaseModel


class TrendRequest(BaseModel):
    values: list[float]


class TrendResponse(BaseModel):
    trend: str
    latest: float