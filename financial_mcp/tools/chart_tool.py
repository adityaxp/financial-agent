from typing import Any


def generate_chart_data(
    labels: list[str],
    values: list[float],
) -> dict[str, Any]:
    return {
        "labels": labels,
        "values": values,
    }