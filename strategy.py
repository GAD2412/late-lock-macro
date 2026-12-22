"""Decision core shared by the simulator and the live bot.

Pure functions: no clock, no network, no randomness. Prices are completed 5-minute closes,
oldest first, so a decision can only see bars that had already closed.
The venue is long-only and cash-only, so every weight is in [0, 1] and they sum to at most `gross`.
"""
import math

DEFAULTS = {
    "signal": "mom",      # mom | rev | brk | hold
    "universe": ("BTC", "ETH", "SOL"),
    "look": (72,),        # lookbacks in 5-minute bars; several are averaged
    "every": 6,           # bars between rotation decisions
    "top": 1,             # coins held at once
    "gross": 0.98,        # share of equity invested when a signal is on
    "floor": 0.0,         # the signal must exceed this to hold a coin rather than cash
    "margin": 0.0,        # a challenger must beat a held coin by this much
    "volnorm": True,      # divide returns by volatility before ranking
    "trail": 0.0,         # leave everything after this fall from the entry-to-date peak (0 = off)
    "lock": 0.0,          # go to cash for good once equity is up this much (0 = off)
    "lock_last": 0,       # allow the lock only in the last this-many bars (0 = any time)
    "giveback": 0.0,      # with a lock: wait until this share of the best gain is lost, then lock
}


def config(**changes):
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    return {**DEFAULTS, **changes}


def volatility(closes, bars=144):
    """Per-bar standard deviation of log returns over the last `bars` bars."""
    tail = closes[-bars - 1:]
    rets = [math.log(b / a) for a, b in zip(tail, tail[1:])]
    if len(rets) < 12:
        return None
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)) or None


def score(cfg, closes):
    """Signal strength of one coin, or None when its history is too short or broken."""
    if cfg["signal"] == "hold":
        return 1.0
    if len(closes) <= max(cfg["look"]) or min(closes[-max(cfg["look"]) - 1:]) <= 0:
        return None
    if cfg["signal"] == "brk":
        look = max(cfg["look"])
        high, low = max(closes[-look - 1:-1]), min(closes[-look - 1:-1])
        return (closes[-1] - high) / (high - low) if high > low else None
    vol = volatility(closes) if cfg["volnorm"] else 1.0
    if not vol:
        return None
    total = 0.0
    for look in cfg["look"]:
        move = math.log(closes[-1] / closes[-1 - look])
        total += move / (vol * math.sqrt(look)) if cfg["volnorm"] else move
    total /= len(cfg["look"])
    return -total if cfg["signal"] == "rev" else total


def new_state():
    return {"bar": 0, "locked": False, "peak": None, "top": 1.0, "held": []}


def should_lock(cfg, state, equity, left):
    if not cfg["lock"] or (cfg["lock_last"] and left > cfg["lock_last"]):
        return False
    if not cfg["giveback"]:
        return equity >= 1 + cfg["lock"]
    top = state["top"]
    return top >= 1 + cfg["lock"] and equity <= top - cfg["giveback"] * (top - 1)


def decide(cfg, state, prices, equity, left):
    """Return target weights {coin: weight}, or None to leave the portfolio alone.

    `prices` maps coin to its completed closes; `equity` is account value over starting value;
    `left` is how many 5-minute bars remain before the race ends.
    `state` is updated in place and is plain JSON, so the live bot can persist it.
    """
    bar = state["bar"]
    state["bar"] = bar + 1
    state["top"] = max(state["top"], equity)
    if state["locked"]:
        return {} if state["held"] else None
    if should_lock(cfg, state, equity, left):
        state["locked"], state["held"] = True, []
        return {}
    if state["held"] and cfg["trail"]:
        state["peak"] = max(state["peak"] or equity, equity)
        if equity <= state["peak"] * (1 - cfg["trail"]):
            state["held"], state["peak"] = [], None
            return {}
    if bar % cfg["every"]:
        return None

    scores = {c: score(cfg, prices[c]) for c in cfg["universe"] if c in prices}
    scores = {c: s for c, s in scores.items() if s is not None}
    held = [c for c in state["held"] if c in scores]
    ranked = sorted(scores, key=lambda c: (-(scores[c] + (cfg["margin"] if c in held else 0.0)), c))
    want = [c for c in ranked if scores[c] > cfg["floor"] or (c in held and scores[c] + cfg["margin"] > cfg["floor"])]
    want = want[:cfg["top"]]
    if sorted(want) == sorted(state["held"]):
        return None
    state["held"], state["peak"] = want, None
    return {c: cfg["gross"] / cfg["top"] for c in want}
