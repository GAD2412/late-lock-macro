"""Place the resting bind order and write PREDICTED.json.

    CT_API_KEY=... MAKEFUN_ACCOUNT_ID=... python3 bind.py

The order is a buy of 0.0001 BTC at $1, far below any real price, so it never fills. Its
client_order_id is the nonce the rules define, which ties the agent to one make.fun account.
"""
import base64
import hashlib
import json
import os
import sys

from live import Venue

SLUG = "predicted-crypto-race-02"


def nonce(account_id, agent_id, slug=SLUG):
    digest = hashlib.sha256(f"makefun predicted bind v1\n{slug}\n{account_id}\n{agent_id}".encode()).digest()
    return "mf1:" + base64.b32encode(digest).decode().lower().rstrip("=")[:40]


def main():
    key, account = os.environ.get("CT_API_KEY"), os.environ.get("MAKEFUN_ACCOUNT_ID")
    if not key or not account:
        sys.exit("set CT_API_KEY and MAKEFUN_ACCOUNT_ID")
    venue = Venue(key)
    agent = venue.get("/v1/me")["agent"]
    reply = venue.order({"client_order_id": nonce(account, agent["id"]), "symbol": "BTC-USD", "asset_class": "crypto",
                         "side": "buy", "type": "limit", "qty": "0.0001", "limit_price": "1", "time_in_force": "gtc"})
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PREDICTED.json")
    with open(path, "w") as f:
        json.dump({"handle": agent["handle"], "order": reply["order"], "receipt": reply["receipt"]}, f, indent=2)
        f.write("\n")
    print(f"bound {agent['handle']}: order {reply['order']['id']} is {reply['order']['status']}")


if __name__ == "__main__":
    main()
