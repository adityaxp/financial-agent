
from financial_mcp.schemas.forecast import ForecastRequest
from financial_mcp.schemas.ratio import RatioRequest
from financial_mcp.schemas.trend import TrendRequest

from financial_mcp.tools.forecast_tool import forecast_growth
from financial_mcp.tools.ratio_tool import calculate_ratios
from financial_mcp.tools.trend_tool import detect_trend


class FinancialMCPService:
    def forecast(
        self,
        values: list[float],
        periods: int = 1,
    ):
        return forecast_growth(
            ForecastRequest(
                values=values,
                periods=periods,
            )
        )

    def ratios(
        self,
        revenue: float,
        net_income: float,
        assets: float,
        liabilities: float,
    ):
        return calculate_ratios(
            RatioRequest(
                revenue=revenue,
                net_income=net_income,
                assets=assets,
                liabilities=liabilities,
            )
        )

    def trend(
        self,
        values: list[float],
    ):
        return detect_trend(
            TrendRequest(
                values=values,
            )
        )