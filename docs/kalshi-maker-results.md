# Kalshi maker-side replay (family N): results

Pre-registration: [docs/specs/2027-01-02-kalshi-maker-preregistration.md](specs/2027-01-02-kalshi-maker-preregistration.md)
(issue #110). Feasibility memo: [docs/research/2027-01-02-kalshi-cef-feasibility.md](research/2027-01-02-kalshi-cef-feasibility.md),
section A. Research only: public GET requests, no key, no account, no orders. Code:
`hft/ml/kalshi_history.py` (cache), `hft/ml/kalshi_maker.py` (replay and statistics),
`scripts/kalshi_maker.py` (`download`, `universe`, `run`, `summarize`). Data stay local in
`data/kalshi/` and `artifacts/kalshi-maker/`; neither is committed.

Status: step 0 in progress (fees read; development-window download running).

## Step 0a: fees (read before any return was computed)

Source status: both official sources were readable on 2027-01-02.

- The [fee page](https://kalshi.com/fee-schedule), rendered in headless Chromium (the
  Playwright MCP browser was not installed, so the cached Playwright Chromium was driven
  over the DevTools protocol). The page's non-standard table is filled from
  `/v1/search/series?fee_types=nonstandard`; its 142 rows were saved, and the rendered
  table (16 pages, "160 total series") was read page by page. The 18 extra rendered rows
  are MLB pre-game series (taker multiplier 0.5 before the game, no maker fee). The page
  lists no upcoming fee changes (`/v1/cached/series/fee_changes` was empty).
- The [fee schedule PDF](https://kalshi.com/docs/kalshi-fee-schedule.pdf), fetched
  same-origin from the rendered page (a direct scripted request returned HTTP 429, as the
  memo found). It reads "Last updated and effective: July 7, 2026".

The machine-readable copy is `data/kalshi/fees.json` (local, not committed), with the raw
page capture and the PDF under `data/kalshi/fees-raw/`.

| Item | Official text (accessed 2027-01-02) |
| --- | --- |
| Taker fee | round up(M x 0.07 x C x P x (1 - P)), M = 1 unless listed |
| Maker fee | round up(M x 0.0175 x C x P x (1 - P)), M = 0 unless listed; charged only when a resting order executes |
| Rounding | "rounds up such that the fee + positionCost is rounded to a centicent" (USD 0.0001) |
| Settlement fee | none |
| Rebates | none on the schedule (the separate liquidity incentive program is not counted, as pre-registered) |
| Combos | maker fee 50% of taker (not in this study) |

Maker-fee series (maker multiplier 1) in the primary categories:

| Category | Series with a maker fee | Listed with no fee at all (multiplier 0) |
| --- | --- | --- |
| Economics | KXAAAGASM, KXCPI, KXCPIYOY, KXEGGS, KXFED, KXFEDDECISION, KXGDP, KXPAYROLLS, KXRATECUTCOUNT, KXU3 | KXCITRINI, KXGDPYEAR, KXLAYOFFSYINFO |
| Financials | KXINXY, KXIPO, KXNASDAQ100Y | none |
| Climate and Weather | none | none |

Across all categories the schedule lists 128 series with a maker fee (106 of the 142
endpoint rows are sports) and 14 with no fee or a reduced multiplier.

How the schedule is applied (fixed here, before any return):

- The schedule is today's. Kalshi's fees in 2021-2024 differed (the survey's Burgi, Deng and
  Whelan figures used 0.07 x P x (1 - P) on both sides); the pre-registration prices fills
  at the current schedule, and the taker-fee stress run brackets the older regime.
- Series matching. Markets from 2021-2024 carry old tickers (`FED-22JUN`, `INXD-22JUN02`),
  and Kalshi has re-parented their events to `KX` series (`INXD-22JUN02` now lists series
  `KXINX`). A fill pays the maker fee if the event's current series ticker, or the
  market's ticker prefix with `KX` prepended, is a listed maker-fee series. So old `FED`,
  `CPI`, `GDP`, `U3` and `PAYROLLS` markets pay it. This errs towards charging.
- The fee is computed per execution (each print that fills part of a resting lot), rounded
  up to the centicent as the PDF states. The memo's reading "round up to the cent" would
  charge more per small fill; the stress run covers the heavier case.
