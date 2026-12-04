"""Allowlisted public links shared by the CNT portal and Streamlit dashboard."""

from .cells import CELLS
from .notebook_catalogue import SINGLE_LABELS, NETWORK_LABELS

SINGLE_ROUTES = {"cell": "Model explorer", "pynn-single": "PyNN notebook",
                 **{key: label for label, key in SINGLE_LABELS.items()}}
PLASTICITY_ROUTES = {
    "balance-stp": "Vogels–Abbott · short-term dynamics",
    "balance-stdp": "Vogels–Abbott · long-term STDP",
}
NETWORK_ROUTES = {"pynn-network": "PyNN E/I benchmark",
                  **PLASTICITY_ROUTES,
                  **{key: label for label, key in NETWORK_LABELS.items()}}


def parse_route(query):
    """Parse display choices only; URL values never select code or file paths."""
    section = query.get("section", "spiking")
    lesson = query.get("lesson", "cell")
    model = query.get("model", "")
    if section == "large-scale" and lesson in {"node", "network"}:
        return {"section": "Large Scale", "tab": "Network" if lesson == "network" else "Single node",
                "lesson": lesson, "model": model if isinstance(model, str) else ""}
    if section == "spiking" and lesson in NETWORK_ROUTES:
        return {"section": "Spiking", "tab": "Network", "lesson": lesson, "model": ""}
    if section == "spiking" and lesson in SINGLE_ROUTES:
        return {"section": "Spiking", "tab": "Single cell", "lesson": lesson,
                "model": model if lesson == "cell" and model in CELLS else ""}
    return {"section": "Spiking", "tab": "Single cell", "lesson": "cell", "model": ""}


def apply_route(route, session):
    """Apply a changed URL once, so ordinary widget reruns retain user choices."""
    signature = tuple(route.items())
    changed = session.get("_cnt_route") != signature
    if changed:
        if route["section"] == "Spiking":
            if route["lesson"] in SINGLE_ROUTES:
                session["single-cell-page"] = SINGLE_ROUTES[route["lesson"]]
            elif route["lesson"] in NETWORK_ROUTES:
                session["spiking-network-page"] = NETWORK_ROUTES[route["lesson"]]
            if route["model"]:
                session["cell-model"] = route["model"]
        session["_cnt_route"] = signature
    return changed
