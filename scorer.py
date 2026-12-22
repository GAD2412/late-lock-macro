"""Local copy of the published scoring rule: annualised MPPM at gamma 10 over daily splits.

MPPM = 365 / (1 - g) * ln(mean over splits of ((1 + r) / (1 + rf)) ** (1 - g))
A liquidation or a ruined split scores -100, as RULES.txt states.
"""
import math

RUIN = -100.0


def mppm(returns, riskfree, gamma=10.0, periods=365):
    if not returns or len(returns) != len(riskfree):
        raise ValueError("one risk-free rate per split, and at least one split")
    if any(1 + r <= 0 for r in returns):
        return RUIN
    mean = sum(((1 + r) / (1 + f)) ** (1 - gamma) for r, f in zip(returns, riskfree)) / len(returns)
    return periods / (1 - gamma) * math.log(mean)


def score_window(window):
    """Score a signed predicted.gg window document (GET /v1/agents/{handle}/window)."""
    splits, gates = window["splits"], window["gates"]
    if gates["liquidations"] > 0 or any(float(s["close_equity"]) <= 0 for s in splits):
        return RUIN
    return mppm([float(s["return"]) for s in splits], [float(s["rf"]) for s in splits])


def eligible(window):
    """The hard gates that a window can show. Returns the list of failures."""
    g, bad = window["gates"], []
    if window["agent"]["status"] == "gone":
        bad.append("agent_status")
    if g["pre_window_fills"]:
        bad.append("pre_window_fills")
    if g["out_of_class_fills"]:
        bad.append("out_of_class_fills")
    if g["window_fills"] < 10:
        bad.append("min_fills")
    if not g["orders_accepted"] or g["tagged_orders"] / g["orders_accepted"] < 0.80:
        bad.append("tagged_orders")
    return bad
