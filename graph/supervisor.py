from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from graph.state import GraphState

from graph.nodes import (
    router_node,
    rag_node,
    risk_node,
    analyst_node,
)


def merge_node(
    state: GraphState,
):
    route = state.get("route")

    if route == "rag":
        final_response = state.get(
            "rag_response",
            "",
        )

    elif route == "analyst":
        final_response = state.get(
            "analyst_response",
            "",
        )

    elif route == "risk":
        final_response = state.get(
            "risk_response",
            "",
        )

    else:
        final_response = (
            state.get("rag_response", "")
            + "\n\n"
            + state.get("analyst_response", "")
            + "\n\n"
            + state.get("risk_response", "")
        )

    return {
        "final_response": final_response
    }


def route_query(state: GraphState) -> str:
    return state.get("route", "rag")


builder = StateGraph(
    GraphState
)

builder.add_node(
    "router",
    router_node,
)

builder.add_node(
    "rag_agent",
    rag_node,
)

builder.add_node(
    "analyst_agent",
    analyst_node,
)

builder.add_node(
    "risk_agent",
    risk_node,
)

builder.add_node(
    "merge",
    merge_node,
)

builder.add_edge(
    START,
    "router",
)

builder.add_conditional_edges(
    "router",
    route_query,
    {
        "rag": "rag_agent",
        "analyst": "analyst_agent",
        "risk": "risk_agent",
    },
)

builder.add_edge(
    "rag_agent",
    "merge",
)

builder.add_edge(
    "analyst_agent",
    "merge",
)

builder.add_edge(
    "risk_agent",
    "merge",
)

builder.add_edge(
    "merge",
    END,
)

graph = builder.compile()