# Cash-yield holding for idle sleeve cash (2026-12-31)

Owner instruction (2026-12-31): build something that makes money. Agent's reasoning: the real
paper portfolio holds about 95% of its budget in cash because the fallback sleeve's 200-day trend
filter is off and the research sleeves deploy little. Idle cash earns nothing on Alpaca. A
0-3 month Treasury bill ETF (default `SGOV`; alternative `BIL`) yields the short-term risk-free
rate (about 4-5% a year in 2026), trades fractionally, has a one-cent spread on a ~$100 share and
daily liquidity. Holding it instead of cash is a certain improvement with no research claim.

## Behaviour

- New optional sleeve setting `cash_symbol` (string, default unset = hold cash). When set, the
  sleeve's undeployed budget is held in `cash_symbol` instead of cash: the fallback sleeve buys it
  when its trend filter is off and sells it to fund the index basket when the filter turns on;
  other sleeves may use it for cash between rebalances only if their spec allows (accruals: not
  in this change).
- The holding is bought at 09:31-10:30 like other decisions, fractional, with the usual fresh-quote
  and spread checks; it is sold first whenever the sleeve needs cash, in the same decision window.
- The rolling multiday guard marks it like any position (price moves are cents; monthly dividends
  arrive as `DIV` activities and are booked by the existing reconcile).
- The forward record and `paper_report` show it as "cash yield" separately from risk positions;
  the dashboard shows it in the trading panel with the same label.
- Shadow runs write shadow rows for it like any other decision. Run identity changes when the
  setting is added (config bytes), so it is added only to configs of runs that have not started.

## Non-goals

No change to the allocator, the guard thresholds, the research sleeves' rules, or the benchmark
comparisons in research (the cash-yield holding is a live-run feature, not a strategy).

## Acceptance

- Unit tests: a fallback sleeve with `cash_symbol` buys it when flat and out of the market, sells
  it before buying the basket, never lets the sleeve exceed its budget, and behaves exactly as
  before when the setting is unset (golden test unchanged).
- `configs/portfolio-v2.toml` sets `cash_symbol = "SGOV"` on the fallback sleeve before the
  2027-01-05 start; `--check-assets` confirms the symbol is fractionable and tradable.
- Docs: operations guide (what the holding is, why, how it appears in records) and trading spec.
