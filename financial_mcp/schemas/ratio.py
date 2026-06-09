from pydantic import BaseModel


class RatioRequest(BaseModel):
    revenue: float
    net_income: float
    assets: float
    liabilities: float


class RatioResponse(BaseModel):
    profit_margin: float
    debt_ratio: float