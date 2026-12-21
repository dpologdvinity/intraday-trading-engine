"""Cheap, honest evaluation of daily-bar long-only ideas on development years.

`signals` holds the rule library; `harness` loads bars (never the reserved test years),
runs an idea with the shared cost model and reports a bootstrap interval, a 3x-cost
check and a deflated Sharpe ratio.
"""
