from financial_mcp.schemas.ratio import (
    RatioRequest,
    RatioResponse,
)


def calculate_ratios(
    request: RatioRequest,
) -> RatioResponse:
    return RatioResponse(
        profit_margin=round(
            (request.net_income / request.revenue)
            * 100,
            2,
        ),
        debt_ratio=round(
            request.liabilities
            / request.assets,
            2,
        ),
    )