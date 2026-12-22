"""Live paper-trading bot for predicted.gg. Standard library only.

    CT_API_KEY=... RACE_COMMIT8=... python3 live.py run      trade until the race ends
    CT_API_KEY=... python3 live.py status                    print account, position and own score

Every 5 minutes strategy.decide sets target weights. Between decisions the bot works towards the
target in small slices, one order at a time, because the venue refuses orders that are large
against recent volume. State is written to disk before every order, so a restart resumes safely:
an order whose fate is unknown is sent again under the same client_order_id, which the venue
answers with the original order instead of a second one. Create a file named STOP to stop trading.
"""
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from decimal import ROUND_DOWN, Decimal

import scorer
import strategy

BASE = "https://api.predicted.gg"  # fixed on purpose: this bot can reach no other trading venue
KRAKEN = "https://api.kraken.com/0/public"
END = dt.datetime(2026, 12, 22, 21, 15, tzinfo=dt.timezone.utc)
WINDOW = "from=2026-12-21T21:15:00Z&to=2026-12-22T21:15:00Z&class=crypto"
LAST_ORDER_SEC = 20          # send nothing this close to the end
FINAL = {"filled", "cancelled", "rejected", "expired"}
SLICE_START, SLICE_MIN, SLICE_MAX = 400.0, 40.0, 2500.0
DUST = 25.0                  # leave a difference smaller than this many dollars alone
CRUMB = 5.0                  # a remainder worth less than this is rounding, not a position
PAUSE = 1.5

# Chosen in research: one purchase of the most volatile coin deep enough to fill, held to the
# end, and sold only if equity is up 3% or more during the last eight hours.
CONFIG = strategy.config(signal="hold", universe=("ZEC",), floor=-1e9, gross=0.98, lock=0.03, lock_last=96)


class Refused(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status} {str(body)[:200]}")
        self.status = status
        self.code = body.get("code") if isinstance(body, dict) else None


class Unknown(Exception):
    """The request may or may not have reached the venue."""


def http(method, url, body=None, headers=None, tries=6):
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(tries):
        request = urllib.request.Request(url, data=data, method=method, headers={
            "accept": "application/json", "content-type": "application/json",
            "user-agent": "race-bot", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=15) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as err:
            raw = err.read()
            if err.code == 429 or err.code >= 500:
                time.sleep(min(30.0, float(err.headers.get("Retry-After") or 2 ** attempt)))
                continue
            try:
                raise Refused(err.code, json.loads(raw)) from None
            except ValueError:
                raise Refused(err.code, raw.decode("utf-8", "replace")) from None
        except (OSError, ValueError):
            time.sleep(min(15.0, 2 ** attempt))
    raise Unknown(f"{method} {url.split('?')[0]} gave no usable answer")


class Venue:
    def __init__(self, key):
        self._auth = {"authorization": f"Bearer {key}"}

    def get(self, path):
        return http("GET", BASE + path, headers=self._auth)

    def order(self, body):
        return http("POST", BASE + "/v1/orders", body, self._auth)


class Prices:
    """Completed 5-minute closes and the current touch from Kraken, the venue's own source."""

    def closes(self, coin):
        rows = http("GET", f"{KRAKEN}/OHLC?pair={coin}USD&interval=5")
        if rows.get("error"):
            raise Unknown(str(rows["error"]))
        series = next(v for k, v in rows["result"].items() if k != "last")
        return [float(r[4]) for r in series[:-1]]  # the last row is still forming

    def bid(self, coin):
        rows = http("GET", f"{KRAKEN}/Ticker?pair={coin}USD")
        return float(next(iter(rows["result"].values()))["b"][0])


def quantity(value):
    return format(Decimal(repr(value)).quantize(Decimal("0.00000001"), ROUND_DOWN), "f")


class Bot:
    def __init__(self, venue, prices, commit8, folder=".", config=CONFIG, now=None, sleep=time.sleep):
        if len(commit8) != 8 or any(c not in "0123456789abcdef" for c in commit8):
            raise ValueError("RACE_COMMIT8 is the first 8 hex characters of the submitted commit")
        self.venue, self.prices, self.commit8, self.config = venue, prices, commit8, config
        self.path, self.logfile = os.path.join(folder, "state.json"), os.path.join(folder, "bot.jsonl")
        self.stopfile = os.path.join(folder, "STOP")
        self.now = now or (lambda: dt.datetime.now(dt.timezone.utc))
        self.sleep = sleep
        self.state = {"commit8": commit8, "seq": 0, "bar": None, "target": None, "slice": SLICE_START,
                      "filled": False, "pending": None, "strategy": strategy.new_state()}
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.state = json.load(f)
            if self.state["commit8"] != commit8:
                raise ValueError("state.json belongs to another commit; orders must carry one commit's tag")

    def save(self):
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.path + ".tmp", self.path)

    def log(self, event, **fields):
        line = json.dumps({"t": self.now().isoformat(timespec="seconds"), "event": event, **fields})
        with open(self.logfile, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def account(self):
        a = self.venue.get("/v1/account")
        skew = abs((dt.datetime.fromisoformat(a["as_of"]) - self.now()).total_seconds())
        if skew > 30:
            raise Unknown(f"local clock is {skew:.0f} s away from the venue's")
        held = {p["symbol"][:-4]: float(p["qty"]) for p in self.venue.get("/v1/positions")["items"]}
        return float(a["equity"]), float(a["starting_cash"]), float(a["cash"]), held

    def decide(self):
        """Run the strategy once per completed 5-minute bar."""
        now = self.now()
        bar = int(now.timestamp() // 300)
        if bar == self.state["bar"]:
            return
        equity, start, _, _ = self.account()
        closes = {c: self.prices.closes(c) for c in self.config["universe"]}
        left = int((END - now).total_seconds() // 300)
        target = strategy.decide(self.config, self.state["strategy"], closes, equity / start, left)
        self.state["bar"] = bar
        if target is not None:
            self.state["target"], self.state["slice"], self.state["filled"] = target, SLICE_START, False
        self.save()
        self.log("bar", equity=round(equity, 2), left=left, target=self.state["target"],
                 locked=self.state["strategy"]["locked"], new=target is not None)

    def settle(self):
        """Send or re-send the pending order and wait for its final state."""
        body = self.state["pending"]
        try:
            reply = self.venue.order(body)
            order = reply["order"]
            self.log("sent", id=body["client_order_id"], side=body["side"], order=order["id"],
                     receipt=reply["receipt"].get("body_hash"))
            for _ in range(40):
                if order["status"] in FINAL:
                    break
                self.sleep(0.4)
                order = self.venue.get(f"/v1/orders/{order['id']}")
                order = order.get("order", order)
            else:
                return False  # still working: keep it pending and look again next time
        except Refused as err:
            order = {"status": "refused", "reason": err.code or str(err.status)}
            if err.status in (401, 403):
                raise
        self.state["pending"] = None
        done = order["status"] == "filled"
        self.state["slice"] = min(SLICE_MAX, self.state["slice"] * 1.25) if done else max(SLICE_MIN, self.state["slice"] / 2)
        self.save()
        self.log("order", id=body["client_order_id"], status=order["status"], reason=order.get("reason"),
                 qty=order.get("filled_qty"), price=order.get("avg_fill_price"), fees=order.get("fees"))
        return done

    def next_order(self):
        """The next slice towards the target, or None when the portfolio is there."""
        target = self.state["target"]
        if target is None:
            return None
        equity, _, cash, held = self.account()
        for coin in sorted(set(held) | set(target)):
            bid, size = self.prices.bid(coin), self.state["slice"]
            gap = target.get(coin, 0.0) * equity - held.get(coin, 0.0) * bid
            if coin not in target and held[coin] * bid > CRUMB:
                # Sell the whole remainder rather than leave a crumb behind.
                qty = held[coin] if held[coin] * bid <= size + DUST else size / bid
                return {"symbol": f"{coin}-USD", "side": "sell", "qty": quantity(qty)}
            spend = min(gap, size, cash * 0.998)
            # Only ever buy up to a fresh target: price drift alone must not cause trading.
            if gap > DUST and spend > DUST and not self.state["filled"]:
                return {"symbol": f"{coin}-USD", "side": "buy", "notional": f"{spend:.2f}"}
        self.state["filled"] = bool(target)
        self.save()
        return None

    def step(self):
        """One pass. Returns False once the race is over."""
        left = (END - self.now()).total_seconds()
        if left <= LAST_ORDER_SEC:
            return False
        if os.path.exists(self.stopfile):
            self.log("stopped", why="STOP file present")
            self.sleep(30)
            return True
        if self.state["pending"]:
            self.settle()
            return True
        self.decide()
        order = self.next_order()
        if order is None:
            self.sleep(min(20.0, 300 - self.now().timestamp() % 300 + 2))
            return True
        self.state["seq"] += 1
        self.state["pending"] = {"client_order_id": f"mf1.{self.commit8}.{self.state['seq']}", "asset_class": "crypto",
                                 "type": "market", "time_in_force": "gtc", **order}
        self.save()
        self.settle()
        self.sleep(PAUSE if self.state["slice"] > SLICE_MIN else 5.0)
        return True

    def run(self):
        self.log("start", commit8=self.commit8, seq=self.state["seq"], config=self.config)
        failures = 0
        while True:
            try:
                if not self.step():
                    break
                failures = 0
            except Refused as err:
                if err.status in (401, 403):
                    self.log("fatal", error=str(err))
                    raise
                self.log("error", error=str(err))
                self.sleep(10)
            except (Unknown, KeyError, ValueError, StopIteration) as err:
                failures += 1
                self.log("error", error=f"{type(err).__name__}: {err}", failures=failures)
                self.sleep(min(60, 2 ** min(failures, 6)))
        self.log("finished", seq=self.state["seq"])


def status(venue):
    a = venue.get("/v1/account")
    me = venue.get("/v1/me")
    handle = me["agent"]["handle"]
    window = venue.get(f"/v1/agents/{handle}/window?{WINDOW}")
    print(json.dumps({"handle": handle, "equity": a["equity"], "cash": a["cash"], "fees": a["fees_total"],
                      "score": scorer.score_window(window), "splits": window["splits"], "gates": window["gates"],
                      "failing_gates": scorer.eligible(window)}, indent=1))


if __name__ == "__main__":
    key = os.environ.get("CT_API_KEY", "").strip()
    if not key:
        sys.exit("CT_API_KEY is not set")
    if sys.argv[1:] == ["status"]:
        status(Venue(key))
    elif sys.argv[1:] == ["run"]:
        Bot(Venue(key), Prices(), os.environ.get("RACE_COMMIT8", ""), os.environ.get("BOT_DIR", ".")).run()
    else:
        sys.exit(__doc__)
