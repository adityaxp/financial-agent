from pydantic import BaseModel


class ForecastRequest(BaseModel):
    values: list[float]
    periods: int = 1


class ForecastResponse(BaseModel):
    current: float
    prediction: float
    growth_rate: float