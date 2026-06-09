from financial_mcp.schemas.trend import (
    TrendRequest,
    TrendResponse,
)


def detect_trend(
    request: TrendRequest,
) -> TrendResponse:
    values = request.values

    if len(values) < 2:
        return TrendResponse(
            trend="unknown",
            latest=values[-1],
        )

    increasing = all(
        values[i] >= values[i - 1]
        for i in range(1, len(values))
    )

    decreasing = all(
        values[i] <= values[i - 1]
        for i in range(1, len(values))
    )

    if increasing:
        trend = "increasing"
    elif decreasing:
        trend = "decreasing"
    else:
        trend = "mixed"

    return TrendResponse(
        trend=trend,
        latest=values[-1],
    )