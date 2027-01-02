# Closed-end fund discount reversion, long-only (family M): results

Evaluation of the [pre-registered CEF discount test](specs/2027-01-02-cef-discount-preregistration.md)
(issue #108), using the data findings of the
[feasibility memo](research/2027-01-02-kalshi-cef-feasibility.md) (section B). Four long-only
rules buy closed-end funds whose discount to NAV is unusually wide against their own history.
They are scored against the equal-weight basket of all eligible funds after costs.

```bash
.venv/bin/python scripts/cef_discount.py universe   # candidates, names, exclusions, sectors
.venv/bin/python scripts/cef_discount.py download   # Tiingo prices and NAVs, 2009-01-01..2022-12-30
.venv/bin/python scripts/cef_discount.py audit      # NAV mapping audit (no returns)
.venv/bin/python scripts/cef_discount.py spreads    # SIP half-spreads of 20 funds (read-only)
taskset -c 0-3,6-9 .venv/bin/python scripts/cef_discount.py run
.venv/bin/python scripts/cef_discount.py summarize --expected 4
```

Data stay in `data/cef/` and artifacts in `artifacts/cef/`; neither is committed. Every request
to Tiingo asked for rows up to 2022-12-30 only, so no holdout (2023-2024) or test-year row
exists on disk. The identity decisions are committed in `configs/cef-identity-overrides.json`.

**Verdict: pending (the run follows this commit).**

The universe, the audit and the spread sample below were committed before any return in this
family was computed.

## Universe (recorded before the run)

Source: the cached Tiingo supported-ticker list (fetched 2026-12-31, 109,909 rows) and Tiingo
metadata names of every candidate symbol, fetched 2027-01-02.

Rules, in order:

1. A NAV series is a row on exchange `NMFQS` whose ticker is `X<base>X`, with `base` one to four
   letters. Nasdaq assigns listed closed-end funds NAV symbols of this form.
2. The price ticker `base` must be listed by Tiingo on a US exchange (NYSE, NASDAQ, NYSE MKT,
   AMEX, NYSE ARCA, BATS) as a Stock or an ETF. Tiingo files closed-end funds under both types.
3. Both listings must overlap 2009-01-01..2022-12-30.
4. Price-ticker names matching BDC, SPAC, interval or tender-offer, or ETF/ETN patterns are
   excluded (patterns in `hft/ml/cef.py`).
5. Sector groups come from the NAV series name by pattern: municipal, loan, option, bond,
   equity, other. Tiingo has no sector field for funds, so the spec's "Tiingo/sponsor sector"
   is approximated by the fund's name. The sector cap of the threshold rules uses these groups.

| Step | Count |
| --- | --- |
| `X<base>X` NAV series on NMFQS | 642 |
| No US-listed price ticker | 80 |
| Listings outside the window | 31 |
| Candidates | 531 |
| Excluded by name (all 15 are ETFs that now hold a former fund ticker) | 15 |
| Kept for download | 516 |

No BDC, SPAC or interval-fund name matched rule 4. Rule 1 already selects listed funds,
because BDCs and unlisted funds rarely carry `X<base>X` NAV symbols. The identity audit below
still found unlisted funds whose NAV symbol collides with a listed stock's ticker.

## NAV mapping audit (recorded before the run)

Prices and NAVs were downloaded with the repository's Tiingo client at 2 requests per second.
513 of 516 price tickers and 515 of 516 NAV symbols returned rows, so 99.8% of kept funds have a
NAV series; 512 have both.

Day-level rules (a missing day has no discount and cannot signal):

- The price or NAV is absent or non-positive.
- |discount| > 60%.
- The NAV repeats the previous NAV for more than 5 consecutive sessions (a carried, stale NAV).
- The NAV moves more than 20% from the previous valid day while the discount moves more than 10
  points. The price did not follow, so the move is a data spike. Splits and real crashes move
  both and are kept.

Fund-level rules (a failing fund is excluded from the panel):

- At least 252 dates with both a price and a NAV.
- At most 2% of those dates with |discount| > 60%.
- At most 2% of those dates removed as spikes.
- Funds whose price-ticker name and NAV name share no name evidence are decided one by one.
  Evidence means a name token of four or more letters appearing, by its first five letters,
  in the other name. The decisions are committed in `configs/cef-identity-overrides.json`. Of 34
  such funds, 4 are the same fund under a rename or an abbreviation (GDL, GOF, ISD, PCM). The
  other 30 are excluded: the price ticker belongs to an operating company or an ETF (Alcon,
  Caterpillar, E.W. Scripps, Invesco QQQ and others), or the NAV symbol belongs to an unlisted
  interval or private-markets fund. Two of the 30 (ALC and SSP) had passed the discount checks
  by coincidence.

| Audit result | Funds |
| --- | --- |
| Pass | 456 |
| Identity decision: exclude | 30 |
| Discount outside +-60% on more than 2% of shared dates | 13 |
| NAV spikes on more than 2% of shared dates | 8 |
| Fewer than 252 shared dates | 5 |
| No price rows or no NAV rows | 4 |

Passing funds by sector group: municipal 153, bond 136, equity 104, other 44, option 10, loan 9.

Notes on the exclusions:

- The 13 discount failures are mostly reused tickers. Four fail narrowly, on 2.8% to 10% of
  their dates. PHK traded at premiums of 60% to 87% on 350 days in 2009-2015. DHG and VLT show
  discounts of 60% to 85% in the first half of 2009. ECC shows premiums above 110% in 2018,
  when its NAV series stops. The rule excludes all four whole. The 2009 cases fall in the
  warm-up year, so a day-level exclusion would have kept DHG and VLT; the fund-level rule
  was fixed first and is kept.
- The 8 spike failures (NTG, TTF, TKF, DSE, EEA, FPL, GER, SPE) have a persistent NAV level
  break that the price does not share. A split recorded on only one of the two series looks
  like this.

Alignment and content checks over all 512 funds with both series:

- The daily price change correlates best with the same day's NAV change for 470 funds. That is
  consistent with Tiingo dating each NAV on the session it values.
- In 25 passing funds the correlation one day later is higher. They are municipal, preferred
  and loan funds, whose NAVs use stale evaluated bond prices, so the price leads the NAV. Their
  correlations at all three lags are low (0.1 to 0.6).
- 500 NAV series have an adjusted close that differs from the raw close. Tiingo adjusts these
  NAV series for distributions, so the NAV-return control uses the adjusted NAV.

Day-rule removals on passing and failing funds: 7,877 stale-NAV days and 2,802 spike days.

30 seeded spot checks (seed 0, all 512 funds with both series):

| Fund | NAV symbol | Name (NAV series) | Sector | Shared dates | First shared | Median discount | Min / max | Outside +-60% | Spikes | Stale | Lag corr -1 / 0 / +1 | NAV adjusted | Name evidence | Audit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACP | XACPX | Avenue Income Credit Strategies Fund | bond | 2,928 | 2011-05-13 | -7.1% | -27.5% / +13.1% | 0 | 0 | 0 | +0.25 / +0.51 / +0.16 | yes | yes | pass |
| AGD | XAGDX | Alpine Global Dynamic Dividend Fund | equity | 3,520 | 2009-01-02 | -13.8% | -57.6% / -4.2% | 0 | 0 | 0 | +0.03 / +0.55 / +0.08 | yes | yes | pass |
| ASG | XASGX | Liberty All Star Growth Fund | equity | 3,519 | 2009-01-02 | -7.8% | -24.6% / +19.9% | 0 | 0 | 0 | -0.01 / +0.71 / +0.10 | yes | yes | pass |
| AWF | XAWFX | AllianceBernstein Global High Income Fund | bond | 3,513 | 2009-01-02 | -7.6% | -26.9% / +9.9% | 0 | 0 | 0 | +0.22 / +0.54 / +0.09 | yes | yes | pass |
| BGY | XBGYX | BlackRock International Growth and Income | equity | 3,522 | 2009-01-02 | -9.6% | -23.1% / +11.2% | 0 | 0 | 0 | -0.00 / +0.75 / +0.05 | yes | yes | pass |
| CIK | XCIKX | Credit Suisse Asset Management Income | bond | 3,516 | 2009-01-02 | -6.5% | -24.1% / +9.1% | 0 | 1 | 118 | +0.09 / +0.23 / +0.04 | yes | yes | pass |
| EIA | XEIAX | Eaton Vance California Municipal Bond II | municipal | 2,506 | 2009-01-02 | -2.9% | -16.5% / +13.8% | 0 | 0 | 1 | +0.20 / +0.25 / +0.16 | yes | yes | pass |
| EMJ | XEMJX | Eaton Vance New Jersey Municipal Bond | municipal | 2,529 | 2009-01-02 | -4.7% | -16.8% / +18.4% | 0 | 0 | 0 | +0.14 / +0.19 / +0.12 | yes | yes | pass |
| ETG | XETGX | Eaton Vance Tax-Advantaged Global Dividend | equity | 3,512 | 2009-01-02 | -6.7% | -26.2% / +5.0% | 0 | 0 | 0 | -0.03 / +0.78 / +0.11 | yes | yes | pass |
| GDV | XGDVX | Gabelli Dividend and Income Trust | equity | 3,523 | 2009-01-02 | -9.2% | -31.7% / -1.2% | 0 | 0 | 0 | -0.09 / +0.83 / +0.06 | yes | yes | pass |
| INF | XINFX | Brookfield Global Listed Infrastructure | other | 2,142 | 2011-08-29 | -10.5% | -23.0% / +19.6% | 0 | 0 | 0 | +0.10 / +0.60 / +0.22 | yes | yes | pass |
| IRL | XIRLX | New Ireland Fund | other | 1,480 | 2017-02-01 | -16.0% | -27.9% / -0.3% | 0 | 0 | 0 | +0.08 / +0.63 / +0.11 | yes | yes | pass |
| JPI | XJPIX | Nuveen Preferred and Income Term Fund | bond | 2,613 | 2012-07-27 | -3.5% | -14.7% / +9.1% | 0 | 0 | 0 | +0.21 / +0.70 / +0.04 | yes | yes | pass |
| JTA | XJTAX | Nuveen Tax-Advantaged Total Return Strategy | bond | 3,245 | 2009-01-02 | -7.9% | -30.5% / +3.8% | 0 | 0 | 0 | +0.01 / +0.66 / +0.09 | yes | yes | pass |
| KED | XKEDX | Kayne Anderson Energy Development Company | equity | 375 | 2017-02-01 | -3.3% | -10.4% / +2.9% | 0 | 0 | 0 | +0.01 / +0.77 / +0.13 | yes | yes | pass |
| MCI | XMCIX | Babson Capital Corporate Investors | bond | 702 | 2009-03-31 | +5.3% | -20.5% / +40.6% | 0 | 1 | 412 | +0.02 / +0.72 / +0.07 | no | yes | pass |
| MFT | XMFTX | BlackRock MuniYield Investment Quality | municipal | 3,084 | 2009-01-02 | -4.7% | -22.9% / +5.5% | 0 | 1 | 0 | +0.08 / +0.07 / +0.10 | yes | yes | pass |
| MHI | XMHIX | Pioneer Municipal High Income Trust | municipal | 3,513 | 2009-01-02 | -3.1% | -28.4% / +16.7% | 0 | 0 | 30 | +0.23 / +0.33 / +0.20 | yes | yes | pass |
| MIW | XMIWX | Eaton Vance Michigan Municipal Bond | municipal | 2,506 | 2009-01-02 | -7.7% | -22.6% / +12.2% | 0 | 0 | 1 | +0.10 / +0.19 / +0.13 | yes | yes | pass |
| MUC | XMUCX | BlackRock MuniHoldings CA Quality | municipal | 3,520 | 2009-01-02 | -7.7% | -24.4% / +3.8% | 0 | 0 | 1 | +0.21 / +0.27 / +0.19 | yes | yes | pass |
| NBW | XNBWX | Neuberger Berman California Intermediate Muni | municipal | 3,521 | 2009-01-02 | -6.4% | -24.6% / +11.2% | 0 | 0 | 0 | +0.03 / +0.27 / +0.19 | yes | yes | pass |
| NHF | XNHFX | NexPoint Credit Strategies Fund | bond | 3,233 | 2009-01-02 | -11.7% | -58.1% / +8.0% | 1 | 0 | 52 | +0.02 / +0.84 / +0.04 | yes | yes | pass |
| NPN | XNPNX | Nuveen Pennsylvania Municipal Value | municipal | 2,970 | 2009-05-04 | -5.0% | -23.8% / +16.0% | 0 | 0 | 7 | +0.09 / +0.16 / +0.07 | yes | yes | pass |
| NUO | XNUOX | Nuveen Ohio Quality Municipal Income | municipal | 3,520 | 2009-01-02 | -9.0% | -21.0% / +13.8% | 0 | 0 | 5 | +0.20 / +0.30 / +0.21 | yes | yes | pass |
| NYH | XNYHX | Eaton Vance New York Municipal Bond II | municipal | 2,506 | 2009-01-02 | -5.2% | -16.6% / +24.3% | 0 | 0 | 0 | +0.12 / +0.23 / +0.09 | yes | yes | pass |
| NZF | XNZFX | Nuveen Municipal Credit Income | municipal | 3,524 | 2009-01-02 | -6.2% | -23.0% / +3.1% | 0 | 0 | 0 | +0.20 / +0.44 / +0.25 | yes | yes | pass |
| PKO | XPKOX | PIMCO Income Opportunity Fund | bond | 3,248 | 2009-01-02 | +3.2% | -25.6% / +18.0% | 0 | 0 | 0 | +0.17 / +0.38 / +0.10 | yes | yes | pass |
| PZC | XPZCX | PIMCO California Municipal Income III | municipal | 3,521 | 2009-01-02 | +6.9% | -12.9% / +29.7% | 0 | 0 | 3 | +0.24 / +0.32 / +0.21 | yes | yes | pass |
| SPE | XSPEX | Special Opportunities Fund | other | 772 | 2016-06-30 | -42.1% | one valid day | 0 | 771 | 0 | +0.05 / +0.21 / +0.01 | no | yes | fail |
| THW | XTHWX | Tekla World Healthcare Fund | equity | 1,481 | 2017-02-01 | -3.2% | -18.0% / +18.5% | 0 | 0 | 0 | -0.07 / +0.77 / +0.01 | yes | yes | pass |

29 of the 30 sampled mappings pass. Discounts sit in plausible ranges, and equity funds show
same-day correlations of 0.55 to 0.83. SPE fails because its NAV level broke in July 2016 while
the price did not. MCI passes, but its NAV is quarterly and stale on 412 days, so it is rarely
eligible.

The spec asked for a spot check against sponsor NAVs. No sponsor source is scriptable, and
CEFConnect blocks scripts and is excluded by the memo. The spot checks above are therefore
internal consistency checks between the two Tiingo series, not external confirmations.

### Survivorship (recorded before the run)

Tiingo's NMFQS list holds no NAV series that ended before 2017. End years of the 642 `X<base>X`
series: 2017 9, 2018 28, 2019 27, 2020 16, 2021 22, 2022 31, 2023 16, 2024 49, 2025 26, 2026 418.
Funds that merged or liquidated in 2010-2016 are missing from the panel. The Investment Company
Institute counted over 600 traditional closed-end funds at the end of 2011; the panel lists 384
that year. Inside 2017-2022 the panel keeps the funds that later closed, and 111 funds leave it
during those years. A merger or liquidation at NAV pays a discount holder, so the gap can bias the
trials either way. The per-year results below separate 2011-2016 from 2017-2022 for this
reason; the split is information, not a trial.

### Eligibility by year

| Year | Funds listed | Eligible on any day | Median eligible per day | Share of eligible days at 25 bp | Funds whose last price falls in the year |
| --- | --- | --- | --- | --- | --- |
| 2009 | 357 | 316 | 0 | 29% | 0 |
| 2010 | 371 | 334 | 328 | 29% | 0 |
| 2011 | 384 | 347 | 339 | 29% | 0 |
| 2012 | 403 | 366 | 357 | 25% | 0 |
| 2013 | 420 | 382 | 372 | 18% | 0 |
| 2014 | 426 | 395 | 384 | 20% | 0 |
| 2015 | 432 | 398 | 395 | 25% | 0 |
| 2016 | 439 | 403 | 400 | 22% | 0 |
| 2017 | 444 | 413 | 402 | 23% | 5 |
| 2018 | 441 | 430 | 410 | 21% | 27 |
| 2019 | 417 | 410 | 396 | 19% | 17 |
| 2020 | 403 | 396 | 389 | 19% | 11 |
| 2021 | 396 | 390 | 362 | 18% | 39 |
| 2022 | 357 | 355 | 342 | 18% | 12 |

2009 is warm-up only: a fund needs 252 sessions of NAV history before it can be eligible. The
trials score entries from 2011, as the spec's folds require.

### Measured spreads (recorded before the run)

SIP quotes from Alpaca's read-only market data for 20 seeded passing funds. The window is
15:50-16:00 New York time, because the rules trade at the close. The sessions are 2019-06-12,
2021-03-10 and 2022-09-14. Each quote update counts once.

| Cost tier of the fund-session | Windows | Median half-spread | 75th percentile | Largest |
| --- | --- | --- | --- | --- |
| 15 bp (63-session dollar volume at least $20 million) | 48 | 8.3 bp | 13.3 bp | 63.2 bp |
| 25 bp (below $20 million) | 12 | 23.3 bp | 42.0 bp | 67.0 bp |
| All | 60 | 10.3 bp | 20.3 bp | 67.0 bp |

The medians by session were 5.1 bp in 2019, 10.8 bp in 2021 and 14.1 bp in 2022. 22% of the
windows were wider than their tier. The 15 bp tier is conservative for the typical fund. The
25 bp tier is about right at the median, and the small-fund tail is wider. The 3x-cost check
covers the tail.

## Method

- Discount d(t) = raw close / raw NAV - 1, with the day rules above.
- z(t) = (d(t) - mean) / standard deviation of the valid d over the 252 sessions ending at t,
  ddof 1.
- Eligible on t: at least 252 valid NAVs so far, at most 10% of the trailing 252 sessions
  missing, and d(t) valid.
- Execution: a signal on t fills at the close of t+1, because NAVs post after midnight. The
  fill needs a positive close and positive volume; a zero-volume exit waits for the next traded
  close. A fund that stops trading leaves at its last close.
- Costs per side: 15 bp, or 25 bp when the trailing 63-session dollar volume through t is below
  $20 million (a sum over 63 sessions, about $317,000 a day). Each side is raised to half a
  cent at the traded price. No slippage is added; the spec lists none.
- Returns use Tiingo's adjusted close, so distributions are reinvested.
- Rules 1-3 (threshold): at most 10 open funds and at most 3 per sector group. Candidates are
  taken most negative z first. Exit at the close after the first day with z >= 0, or at the
  close 63 (126) sessions after entry. A slot frees the session after an exit.
- Rule 4 (rank): on each month's first session, the 10 eligible funds with the most negative
  d(t) minus their 252-session mean enter at the next close and are held 63 sessions. Cohorts
  overlap, and no sector cap applies, because the spec states none for this rule.
- Benchmark of each trade: the equal-weight basket of every fund eligible on its signal day and
  tradable on its entry day, held cost-free over the trade's own window.
- Series: the entry-day cohort series of the idea harness (`hft.ml.wave2.write_variant`). A
  row's value is the mean net return of the trades that entered at its close. Folds are the
  calendar years 2011-2022 of the entry. Trades whose exit would fall after 2022-12-30 are
  dropped and counted.
- Statistics: hold = the rule's maximum hold for annualisation and the bootstrap block. The
  98.75% moving-block bootstrap runs on the pooled difference to the basket. The 3x check is
  the pooled mean net at 3x costs (`per_fold_3x=False`, as the spec's "3x > 0"). Deflated
  Sharpe at ledger trials + 4, in the ledger form and the full form. CSCV PBO runs across the 4
  trials on the per-session basis, because the holds differ.
- Pass: interval low > 0, 3x > 0 and excess over the basket > 0. Candidate: pass, ledger-form
  DSR >= 0.9 and PBO < 0.5.

## Results

Pending.
