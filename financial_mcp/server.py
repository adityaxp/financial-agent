from fastapi import FastAPI
from fastapi_mcp import FastApiMCP

from financial_mcp.schemas.forecast import ForecastRequest
from financial_mcp.schemas.ratio import RatioRequest
from financial_mcp.schemas.trend import TrendRequest

from financial_mcp.tools.forecast_tool import forecast_growth
from financial_mcp.tools.ratio_tool import calculate_ratios
from financial_mcp.tools.trend_tool import detect_trend


app = FastAPI(
    title="Financial Intelligence MCP",
    version="1.0.0",
)


@app.post(
    "/forecast",
    summary="Forecast Financial Growth",
    description=(
        "Predict future financial values from historical data "
        "using linear regression. Useful for forecasting "
        "revenue, net income, cash flow, or other financial metrics."
    ),
    tags=["Forecasting"],
)
async def forecast(
    request: ForecastRequest,
):
    return forecast_growth(request)


@app.post(
    "/ratios",
    summary="Calculate Financial Ratios",
    description=(
        "Calculate important financial ratios such as "
        "profit margin and debt ratio from company financials."
    ),
    tags=["Financial Analysis"],
)
async def ratios(
    request: RatioRequest,
):
    return calculate_ratios(request)


@app.post(
    "/trend",
    summary="Detect Financial Trends",
    description=(
        "Analyze historical financial values and determine "
        "whether the trend is increasing, decreasing, or mixed."
    ),
    tags=["Trend Analysis"],
)
async def trend(
    request: TrendRequest,
):
    return detect_trend(request)


mcp = FastApiMCP(
    app,
    name="Financial Intelligence MCP",
)

mcp.mount_http()