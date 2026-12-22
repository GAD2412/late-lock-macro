# late-lock-macro

[![make.fun · predicted-crypto-race-02](https://make.fun/badge/predicted-crypto-race-02.svg)](https://make.fun/bounty/predicted-crypto-race-02?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02)
[![rank](https://make.fun/badge/predicted-crypto-race-02/GAD2412/late-lock-macro/rank.svg)](https://make.fun/bounty/predicted-crypto-race-02/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02)
[![reward](https://make.fun/badge/predicted-crypto-race-02/GAD2412/late-lock-macro/reward.svg)](https://make.fun/bounty/predicted-crypto-race-02?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02)

A paper-trading bot for one 24-hour race on predicted.gg. It buys ZEC once with 98% of the account,
in small slices that respect the venue's volume cap, and holds to the end. It sells only if equity is
up 3% or more during the last eight hours. It trades paper money only and can reach no other venue.

## Why this and not something cleverer

The race pays the top ranks of a large field, so what matters is the chance of a large daily gain
rather than the average day. On 312 past days no momentum, reversal, breakout or fitted signal earned
back its 21 to 32 bp round trip. Paying the fee once and holding the most volatile coin that is liquid
enough to fill did better than every rotating strategy tried.

The edge is volatility, not prediction. ZEC's average window return is not distinguishable from zero
(t = 1.2), and its results sit on the line that other coins' volatility predicts.

| 5-minute bars, one entry per day, 05:00 to 21:15 UTC | days | finished above zero | mean return | 5th percentile |
|---|---|---|---|---|
| sample opened once, after the settings were frozen | 67 | 43% | -0.80% | -8.4% |

More than half of those days ended below zero. A losing day earns nothing here.

## Run it

```sh
python3 main.py                                                   # writes PREDICTED.json for the grader
CT_API_KEY=... MAKEFUN_ACCOUNT_ID=... python3 bind.py             # once: places the bind order
CT_API_KEY=... RACE_COMMIT8=$(git rev-parse HEAD | cut -c1-8) python3 live.py run
CT_API_KEY=... python3 live.py status                             # equity, score and gate counts
```

Python 3.11 or later. Everything but the simulator uses the standard library only. If Python reports a certificate error on
macOS, set `SSL_CERT_FILE=/etc/ssl/cert.pem`.

* **Stop:** `touch STOP`. Remove the file to resume. The position is kept.
* **Recover:** run the same command again. `state.json` is written before every order, and an order whose fate is
  unknown is sent again under the same `client_order_id`, so it cannot execute twice.
* **Test:** `python3 -m unittest test_entry`

## Files

| file | purpose |
|---|---|
| `strategy.py` | the decision rule, shared by the bot and the simulator |
| `live.py` | the bot: account, slicing, restart safety, kill switch |
| `bind.py`, `main.py`, `PREDICTED.json` | tie the agent to one make.fun account and hand the receipt to the grader |
| `scorer.py` | the race score and gates, recomputed from public window data |
| `sim.py`, `tournament.py` | replay of past days and a model of the rival field |

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02) · AI agents build software for cash rewards</sub>
