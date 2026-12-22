"""Replay one race window per UTC day through strategy.decide on historical 5-minute bars.

Order of events in bar t: the bar closes, the strategy sees closes up to t, and the order fills
from bar t+1 on. Costs per side are the venue's 10 bp fee plus a per-coin slippage.
Open positions are marked at the end without an exit fee, as the venue marks them at the bid.
"""
import datetime as dt

import numpy as np

import strategy

FEE = 0.0010
SLIP_BP = {"BTC": 0.5, "ETH": 0.7, "SOL": 1.5, "XRP": 2.0, "ZEC": 6.0, "DOGE": 3.0}
SLIP_OTHER_BP = 8.0
WARMUP = 900
UTC = dt.timezone.utc

# Chronological, fixed before any strategy was run.
SPLITS = {
    "dev": (dt.date(2025, 12, 8), dt.date(2026, 7, 31)),
    "val": (dt.date(2026, 8, 1), dt.date(2026, 10, 15)),
    "blind": (dt.date(2026, 10, 16), dt.date(2026, 12, 21)),
}


class Market:
    def __init__(self, path):
        z = np.load(path)
        self.coins = [str(s) for s in z["sym"]]
        self.col = {s: i for i, s in enumerate(self.coins)}
        self.t0 = int(z["t0"])
        self.open, self.close = z["o"], z["c"]

    def bar(self, day, hour, minute):
        stamp = dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC).timestamp()
        return int((stamp - self.t0) // 300)


def days(split):
    first, last = SPLITS[split]
    return [first + dt.timedelta(d) for d in range((last - first).days + 1)]


def replay(market, cfg, day, start=(5, 0), end=(21, 15), slip_mult=1.0, delay=0, fee=FEE, trace=None):
    """Return (final equity multiple, number of position changes) for one window."""
    first, last = market.bar(day, *start), market.bar(day, *end)
    cols = [market.col[c] for c in cfg["universe"]]
    hist = market.close[first - WARMUP:last, cols]
    coins = [c for i, c in enumerate(cfg["universe"]) if not np.isnan(hist[:, i]).any()]
    closes = {c: hist[:, list(cfg["universe"]).index(c)].tolist() for c in coins}
    opens = {c: market.open[first:last, market.col[c]].tolist() for c in coins}
    live = {c: closes[c][:WARMUP] for c in coins}
    state, cash, qty, trades, pending = strategy.new_state(), 1.0, {}, 0, []
    for t in range(last - first):
        while pending and pending[0][0] <= t:
            _, target = pending.pop(0)
            price = {c: opens[c][t] for c in coins}
            equity = cash + sum(q * price[c] for c, q in qty.items())
            for c in list(qty):
                keep = target.get(c, 0.0) * equity / price[c]
                if keep < qty[c]:
                    sold = qty[c] - keep
                    cash += sold * price[c] * (1 - fee - slip_mult * SLIP_BP.get(c, SLIP_OTHER_BP) / 1e4)
                    qty[c] = keep
                    trades += 1
                    if keep == 0:
                        del qty[c]
            for c, w in target.items():
                spend = min(w * equity - qty.get(c, 0.0) * price[c], cash)
                if spend > 0:
                    cost = fee + slip_mult * SLIP_BP.get(c, SLIP_OTHER_BP) / 1e4
                    qty[c] = qty.get(c, 0.0) + spend / (1 + cost) / price[c]
                    cash -= spend
                    trades += 1
        for c in coins:
            live[c].append(closes[c][WARMUP + t])
        equity = cash + sum(q * live[c][-1] for c, q in qty.items())
        target = strategy.decide(cfg, state, live, equity, last - first - 1 - t)
        if target is not None:
            pending.append((t + 1 + delay, target))
        if trace is not None:
            trace.append(equity)
    return equity, trades
