"""python3 -m unittest -v test_entry   (numpy is needed for the simulator tests only)"""
import datetime as dt
import importlib.util
import json
import math
import os
import tempfile
import unittest
from unittest import mock

import live
import scorer
import strategy

UTC = dt.timezone.utc


class Scorer(unittest.TestCase):
    def test_hand_values(self):
        # One split of +1% with no risk-free rate is 365 * ln(1.01).
        self.assertAlmostEqual(scorer.mppm([0.01], [0.0]), 365 * math.log(1.01), places=9)
        # Two splits, 0% and +1%: -365/9 * ln((1 + 1.01**-9) / 2).
        self.assertAlmostEqual(scorer.mppm([0.0, 0.01], [0, 0]), -365 / 9 * math.log((1 + 1.01 ** -9) / 2), places=9)
        self.assertEqual(scorer.mppm([0.0, 0.0], [0.0, 0.0]), 0.0)
        self.assertLess(scorer.mppm([0.0, 0.0], [1e-5, 1e-5]), 0.0)
        self.assertEqual(scorer.mppm([0.5, -1.0], [0, 0]), scorer.RUIN)
        with self.assertRaises(ValueError):
            scorer.mppm([], [])

    def test_volatile_days_score_below_steady_days(self):
        self.assertLess(scorer.mppm([0.05, -0.04], [0, 0]), scorer.mppm([0.005, 0.0], [0, 0]))

    def test_single_return_is_monotone(self):
        marks = [scorer.mppm([0.0, r], [1e-5, 8e-5]) for r in (-0.1, -0.01, 0.0, 0.01, 0.03, 0.1)]
        self.assertEqual(marks, sorted(marks))

    def test_board_row(self):
        # Rival on the official board, 22 Dec 02:27 UTC: total return 0.0983357%, shown score 0.174.
        # The split was 0% then 0.0983%; the risk-free part accrues at about 4.3% a year.
        rf = (0.0000134, 0.0000134 * 147 / 165)
        self.assertAlmostEqual(scorer.mppm([0.0, 0.000983357], rf), 0.174, delta=0.002)

    def test_gates(self):
        gates = {"pre_window_fills": 0, "out_of_class_fills": 0, "window_fills": 10, "orders_accepted": 5,
                 "tagged_orders": 4, "liquidations": 0}
        window = {"agent": {"status": "active"}, "gates": gates, "splits": [{"return": "0.9", "rf": "0", "close_equity": "190000"}]}
        self.assertEqual(scorer.eligible(window), [])
        gates.update(window_fills=9, tagged_orders=3)
        self.assertEqual(scorer.eligible(window), ["min_fills", "tagged_orders"])
        gates["liquidations"] = 1
        self.assertEqual(scorer.score_window(window), scorer.RUIN)


class Strategy(unittest.TestCase):
    def test_race_config_buys_once_and_locks_late(self):
        state, prices = strategy.new_state(), {"ZEC": [600.0] * 10}
        self.assertEqual(strategy.decide(live.CONFIG, state, prices, 1.0, 190), {"ZEC": 0.98})
        self.assertIsNone(strategy.decide(live.CONFIG, state, prices, 1.05, 97))   # too early to lock
        self.assertIsNone(strategy.decide(live.CONFIG, state, prices, 1.0299, 90))  # not enough gain
        self.assertEqual(strategy.decide(live.CONFIG, state, prices, 1.03, 96), {})
        self.assertIsNone(strategy.decide(live.CONFIG, state, prices, 1.2, 50))    # locked for good

    def test_unknown_setting_is_an_error(self):
        with self.assertRaises(ValueError):
            strategy.config(lokc=0.1)

    def test_momentum_picks_the_stronger_coin(self):
        up = [100 * 1.001 ** i * (1 + 0.0005 * (-1) ** i) for i in range(200)]
        flat = [100 * (1 + 0.0005 * (-1) ** i) for i in range(200)]
        cfg = strategy.config(universe=("BTC", "ETH"), look=(72,))
        self.assertEqual(list(strategy.decide(cfg, strategy.new_state(), {"BTC": flat, "ETH": up}, 1, 9)), ["ETH"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed")
class Simulator(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import sim
        self.np, self.sim = np, sim
        market = sim.Market.__new__(sim.Market)
        market.coins, market.col = ["ZEC", "BTC"], {"ZEC": 0, "BTC": 1}
        market.t0 = int(dt.datetime(2026, 1, 1, tzinfo=UTC).timestamp())
        rng = np.random.default_rng(3)
        market.close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, (3000, 2)), axis=0))
        market.open = np.vstack([market.close[:1], market.close[:-1]])
        self.market, self.day = market, dt.date(2026, 1, 9)
        self.hold = strategy.config(signal="hold", universe=("ZEC",), floor=-1e9, gross=1.0)

    def expected_hold(self):
        a, b = self.market.bar(self.day, 5, 0), self.market.bar(self.day, 21, 15)
        cost = 0.0010 + 0.0006
        return self.market.close[b - 1, 0] / self.market.open[a + 1, 0] / (1 + cost)

    def test_hold_matches_hand_calculation(self):
        self.assertAlmostEqual(self.sim.replay(self.market, self.hold, self.day)[0], self.expected_hold(), places=12)

    def test_delay_moves_the_fill(self):
        a, b = self.market.bar(self.day, 5, 0), self.market.bar(self.day, 21, 15)
        want = self.market.close[b - 1, 0] / self.market.open[a + 3, 0] / 1.0016
        self.assertAlmostEqual(self.sim.replay(self.market, self.hold, self.day, delay=2)[0], want, places=12)

    def test_a_missing_fee_would_be_noticed(self):
        self.assertNotAlmostEqual(self.sim.replay(self.market, self.hold, self.day, fee=0.0)[0], self.expected_hold(), places=5)

    def test_the_future_cannot_change_the_past(self):
        cfg = strategy.config(universe=("ZEC", "BTC"), look=(12,), every=1)
        before, after = [], []
        self.sim.replay(self.market, cfg, self.day, trace=before)
        cut = self.market.bar(self.day, 12, 0)
        self.market.close[cut:] *= 1.5
        self.market.open[cut + 1:] *= 1.5
        self.sim.replay(self.market, cfg, self.day, trace=after)
        n = cut - self.market.bar(self.day, 5, 0)
        self.assertEqual(before[:n], after[:n])
        self.assertNotEqual(before[n:], after[n:])

    def test_replay_is_deterministic(self):
        cfg = strategy.config(universe=("ZEC", "BTC"), look=(12,), every=1)
        self.assertEqual(self.sim.replay(self.market, cfg, self.day), self.sim.replay(self.market, cfg, self.day))


class FakeVenue:
    """Enough of the venue to exercise the bot: idempotent orders, a volume cap and lost replies."""

    def __init__(self, clock, cap=1000.0):
        self.clock, self.cap, self.price = clock, cap, 600.0
        self.cash, self.qty, self.orders, self.sent, self.lose = 100000.0, 0.0, {}, 0, 0

    def get(self, path):
        if path == "/v1/account":
            return {"equity": str(self.cash + self.qty * self.price), "starting_cash": "100000", "cash": str(self.cash),
                    "as_of": self.clock().isoformat()}
        if path == "/v1/positions":
            return {"items": [{"symbol": "ZEC-USD", "qty": str(self.qty)}] if self.qty > 0 else []}
        return next(o for o in self.orders.values() if path.endswith(o["id"]))

    def order(self, body):
        self.sent += 1
        key = body["client_order_id"]
        if key not in self.orders:
            qty = float(body["qty"]) if "qty" in body else float(body["notional"]) / self.price
            order = {"id": f"ord_{len(self.orders)}", "side": body["side"], "status": "filled", "filled_qty": str(qty)}
            if qty * self.price > self.cap:
                order.update(status="rejected", reason="volume_cap", filled_qty="0")
            elif body["side"] == "buy":
                assert qty * self.price * 1.001 <= self.cash + 1e-6, "venue is cash only"
                self.cash -= qty * self.price * 1.001
                self.qty += qty
            else:
                assert qty <= self.qty + 1e-9, "venue has no shorts"
                self.cash += qty * self.price * 0.999
                self.qty = max(0.0, self.qty - qty)
            self.orders[key] = order
        if self.lose:
            self.lose -= 1
            raise live.Unknown("reply lost")
        return {"order": self.orders[key], "receipt": {"body_hash": "x"}}


class LiveBot(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.time = dt.datetime(2026, 12, 22, 5, 0, 3, tzinfo=UTC)
        self.venue = FakeVenue(lambda: self.time)
        self.prices = mock.Mock(closes=lambda c: [self.venue.price] * 10, bid=lambda c: self.venue.price)
        quiet = mock.patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)
        self.bot = self.make()

    def make(self, commit="0123abcd"):
        return live.Bot(self.venue, self.prices, commit, self.folder.name, now=lambda: self.time, sleep=self.sleep)

    def sleep(self, seconds):
        self.time += dt.timedelta(seconds=seconds)

    def drive(self, until):
        while self.time < until and self.bot.step():
            self.sleep(0.5)

    def test_buys_to_target_under_the_volume_cap_then_rests(self):
        self.drive(self.time + dt.timedelta(minutes=40))
        self.assertAlmostEqual(self.venue.qty * 600 / 100000, 0.98, delta=0.003)
        self.assertTrue(all(k.startswith("mf1.0123abcd.") for k in self.venue.orders))
        self.assertGreater(sum(o["status"] == "filled" for o in self.venue.orders.values()), 10)
        count = len(self.venue.orders)
        self.venue.price = 500.0  # a fall must not trigger more buying
        self.drive(self.time + dt.timedelta(hours=2))
        self.assertEqual(len(self.venue.orders), count)

    def test_full_investment_never_overdraws(self):
        self.bot.config = {**live.CONFIG, "gross": 1.0}
        self.drive(self.time + dt.timedelta(minutes=40))
        self.assertGreater(self.venue.qty * 600, 99000)
        self.assertGreaterEqual(self.venue.cash, 0)

    def test_locks_the_gain_only_late(self):
        self.drive(self.time + dt.timedelta(minutes=40))
        self.venue.price = 630.0
        self.drive(dt.datetime(2026, 12, 22, 13, 0, tzinfo=UTC))
        self.assertGreater(self.venue.qty, 0)
        self.drive(dt.datetime(2026, 12, 22, 14, 30, tzinfo=UTC))
        self.assertLess(self.venue.qty * 630, 0.01)
        self.assertGreater(self.venue.cash, 104000)
        count = self.venue.sent
        self.drive(self.time + dt.timedelta(hours=1))
        self.assertEqual(self.venue.sent, count)  # a rounding crumb must not keep it trading

    def test_lost_reply_never_doubles_an_order(self):
        self.venue.lose = 1
        with self.assertRaises(live.Unknown):
            self.bot.step()
        self.assertIsNotNone(self.bot.state["pending"])
        self.bot = self.make()  # crash and restart from disk
        self.bot.step()
        self.assertEqual((self.venue.sent, len(self.venue.orders)), (2, 1))
        self.assertIsNone(self.bot.state["pending"])

    def test_order_numbers_continue_after_restart(self):
        for _ in range(3):
            self.bot.step()
        self.bot = self.make()
        self.bot.step()
        self.assertEqual(sorted(int(k.split(".")[2]) for k in self.venue.orders), [1, 2, 3, 4])

    def test_stop_file_and_deadline(self):
        open(self.bot.stopfile, "w").close()
        self.assertTrue(self.bot.step())
        self.assertEqual(self.venue.sent, 0)
        os.remove(self.bot.stopfile)
        self.time = live.END - dt.timedelta(seconds=10)
        self.assertFalse(self.bot.step())
        self.assertEqual(self.venue.sent, 0)

    def test_wrong_clock_stops_trading(self):
        self.venue.clock = lambda: self.time - dt.timedelta(minutes=5)
        with self.assertRaises(live.Unknown):
            self.bot.step()
        self.assertEqual(self.venue.sent, 0)

    def test_state_is_tied_to_one_commit(self):
        self.bot.step()
        with self.assertRaises(ValueError):
            self.make("ffffffff")
        with self.assertRaises(ValueError):
            self.make("not-hex!")

    def test_log_is_json_and_holds_no_key(self):
        self.bot.step()
        with open(self.bot.logfile) as f:
            events = [json.loads(line)["event"] for line in f]
        self.assertEqual(events[0], "bar")
        self.assertNotIn("authorization", json.dumps(self.bot.state).lower())


if __name__ == "__main__":
    unittest.main()
