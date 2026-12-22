"""Virtual leaderboards: replay candidates against a model of the real field on past days.

The field file holds, for each bound rival, the public facts at the snapshot: first-split return,
second-split return so far, current weights and the largest gross exposure it has shown.
For each past day a rival either keeps its current weights or trades a reference strategy at its
own gross exposure. As many late entrants again start from zero. This is a model, not the rivals'
real code, so the ranks it gives compare candidates; they are not odds of winning the contest.
"""
import json
import multiprocessing as mp
import sys

import numpy as np

import scorer
import sim
from strategy import config

RF = (0.0000134, 0.0000850)
MAJORS = ("BTC", "ETH", "SOL")
LIQUID = ("BTC", "ETH", "SOL", "XRP", "ZEC")
ALWAYS = -1e9

REFERENCE = {
    "hold-btc": config(signal="hold", universe=("BTC",), floor=ALWAYS),
    "hold-eth": config(signal="hold", universe=("ETH",), floor=ALWAYS),
    "hold-sol": config(signal="hold", universe=("SOL",), floor=ALWAYS),
    "hold-zec": config(signal="hold", universe=("ZEC",), floor=ALWAYS),
    "hold-basket": config(signal="hold", top=3, floor=ALWAYS),
    "mom-1h": config(look=(12,), every=3),
    "mom-3h": config(look=(36,), every=6),
    "mom-6h": config(look=(72,), every=6),
    "mom-12h": config(look=(144,), every=12),
    "mom-24h": config(look=(288,), every=12),
    "trend-basket": config(look=(72,), every=6, top=3),
    "trend-lock1": config(look=(72, 144), every=6, top=3, lock=0.01),
    "trend-trail1": config(look=(72,), every=6, trail=0.01),
    "breakout-4h": config(signal="brk", look=(48,), every=1, trail=0.01),
    "breakout-12h": config(signal="brk", look=(144,), every=1, trail=0.015),
    "dip-3h": config(signal="rev", look=(36,), every=6, floor=1.0),
    "dip-1h": config(signal="rev", look=(12,), every=3, floor=1.5),
    "dip-basket": config(signal="rev", look=(72,), every=12, top=3, floor=0.5),
    "rotate-liquid": config(look=(72,), universe=LIQUID),
    "rotate-lock2": config(look=(72,), universe=LIQUID, lock=0.02),
}

_market = None


def _start(path):
    global _market
    _market = sim.Market(path)


def _run(job):
    name, cfg, split, options = job
    out = [sim.replay(_market, cfg, day, **options) for day in sim.days(split)]
    return name, [e - 1 for e, _ in out], [n for _, n in out]


def returns(path, configs, split, **options):
    """{name: array of window returns} and {name: mean position changes}."""
    jobs = [(name, cfg, split, options) for name, cfg in configs.items()]
    with mp.Pool(8, _start, (path,)) as pool:
        rows = pool.map(_run, jobs, chunksize=1)
    return {n: np.array(r) for n, r, _ in rows}, {n: float(np.mean(t)) for n, _, t in rows}


def field_scores(rivals, reference, moves, draws, seed):
    """Sorted rival scores, best first: array of draws x days x rivals."""
    rng = np.random.default_rng(seed)
    names = list(reference)
    ref = np.array([reference[n] for n in names])
    zero = [{"r1": 0.0, "r2": 0.0, "w": {}, "gross": r["gross"]} for r in rivals]
    pool = rivals + zero
    r1 = np.array([p["r1"] for p in pool])
    r2 = np.array([p["r2"] for p in pool])
    gross = np.array([p["gross"] for p in pool])
    keep = np.array([sum(w * moves[c] for c, w in p["w"].items() if c in moves) + np.zeros(ref.shape[1]) for p in pool])
    fresh = np.array([not p["w"] for p in pool])
    out = []
    for _ in range(draws):
        pick = rng.integers(len(names), size=len(pool))
        trade = fresh | (rng.random(len(pool)) < 0.5)
        day2 = np.where(trade[:, None], gross[:, None] * ref[pick], keep)
        total = (1 + r2)[:, None] * (1 + day2) - 1
        g1 = ((1 + r1) / (1 + RF[0])) ** -9
        g2 = ((1 + total) / (1 + RF[1])) ** -9
        out.append(-np.sort(365 / 9 * np.log((g1[:, None] + g2) / 2), axis=0).T)
    return np.array(out)


def leaderboard(field, r2):
    """Rank statistics of one candidate's daily returns against the modelled field."""
    own = np.array([scorer.mppm([0.0, r], RF) for r in r2])
    rank = 1 + (field > own[None, :, None]).sum(axis=2)
    paid = own > 0
    prize = np.select([rank == 1, rank == 2, rank == 3, rank <= 10, rank <= 25], [40, 15, 10, 2, 1.4], 0) * paid
    freq = {f"top{k}": float(((rank <= k) & paid).mean()) for k in (1, 3, 5, 10, 25)}
    return {**freq, "prize": float(prize.mean()), "positive": float(paid.mean()), "rank": float(np.median(rank)),
            "mean": float(r2.mean()), "median": float(np.median(r2)), "p05": float(np.quantile(r2, 0.05)),
            "score": float(np.median(own))}


def evaluate(path, field_file, configs, split, draws=12, seed=7, **options):
    rivals = json.load(open(field_file))
    # Rivals always trade under realistic costs; `options` stresses the candidate alone.
    reference, _ = returns(path, REFERENCE, split)
    hold = {c: config(signal="hold", universe=(c,), floor=ALWAYS, gross=1.0) for c in LIQUID}
    moves, _ = returns(path, hold, split, fee=0.0, slip_mult=0.0)
    field = field_scores(rivals, reference, moves, draws, seed)
    own, trades = returns(path, configs, split, **options)
    table = {n: {**leaderboard(field, own[n]), "trades": trades[n]} for n in configs}
    bar = {f"need{k}": float(np.median(field[:, :, k - 1])) for k in (1, 3, 5, 10, 25)}
    return table, own, bar


def show(table, limit=25, key="prize"):
    cols = ("top1", "top3", "top5", "top25", "prize", "positive", "rank", "mean", "median", "p05", "trades")
    print(f"{'candidate':34s}" + "".join(f"{c:>9s}" for c in cols))
    for name in sorted(table, key=lambda n: -table[n][key])[:limit]:
        r = table[name]
        cells = [f"{r[c] * 100:8.2f}%" if c in cols[:4] + ("positive", "mean", "median", "p05") else f"{r[c]:9.1f}" for c in cols]
        print(f"{name[:34]:34s}" + "".join(cells))


if __name__ == "__main__":
    result, _, need = evaluate(sys.argv[1], sys.argv[2], REFERENCE, sys.argv[3] if len(sys.argv) > 3 else "dev")
    print("median score needed", need)
    show(result)
