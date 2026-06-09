import numpy as np

from financial_mcp.schemas.forecast import (
    ForecastRequest,
    ForecastResponse,
)


def forecast_growth(
    request: ForecastRequest,
) -> ForecastResponse:
    values = request.values

    if len(values) < 2:
        raise ValueError(
            "At least 2 values required"
        )

    x = np.arange(len(values))

    slope, intercept = np.polyfit(
        x,
        values,
        1,
    )

    future_x = (
        len(values)
        + request.periods
        - 1
    )

    prediction = (
        slope * future_x
    ) + intercept

    growth_rate = (
        (prediction - values[-1])
        / values[-1]
    ) * 100

    return ForecastResponse(
        current=values[-1],
        prediction=round(prediction, 2),
        growth_rate=round(growth_rate, 2),
    )