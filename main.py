"""Sandbox entrypoint: hand the bind receipt to the grader.

The grader runs this offline, twice, and compares the output byte for byte. Live trading is done
by live.py on the entrant's own machine.
"""
import os
import sys

here = os.environ.get("MAKEFUN_BOT_DIR") or os.path.dirname(os.path.abspath(__file__))
out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

try:
    with open(os.path.join(here, "PREDICTED.json"), "rb") as source:
        receipt = source.read()
except OSError as err:
    sys.exit(f"PREDICTED.json is missing: {err}")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "PREDICTED.json"), "wb") as target:
    target.write(receipt)
