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

## Amendment (2027-01-01, implementation and review)

- The portfolio order path applies the fresh-quote check only (a last IEX trade at most 10
  minutes old and a day limit 1% above it); it has no bid/ask spread check, and none is added
  for the cash holding, whose spread is about one cent.
- A read-only check found SGOV's first IEX trade of 2026-12-31 at 09:58:59 ET. The account guard
  and the holding's shadow-row open therefore use its latest trade of any age; its orders still
  need a fresh trade. That is why `cash_symbol` must be a Treasury bill or money-market ETF.
- "Never exceeds its budget" is held within a 2% band: a resizing session trims the holding once
  it is worth more than 102% of the sleeve's capital, so a week's accrued yield is not sold.
- The buy is attempted once per session while the sleeve is out of the market and flat (a state,
  not a one-off entry). "Sold first" holds across the account: sleeves with a cash holding
  rebalance first, and every sleeve's buys wait while a cash holding's sale is in flight.
- `configs/portfolio-v2-fallback.toml` is the same run without the accruals sleeve, the
  contingency for the 2027-01-04 restructure if the family J amendment fails.
