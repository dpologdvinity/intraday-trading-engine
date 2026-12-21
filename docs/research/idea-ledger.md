# Idea ledger

Every idea tried with `scripts/try_idea.py --record` is one row below, passes and
failures alike. The ledger exists for multiple-testing honesty: the more ideas are
tried, the more likely one looks good by luck, so the deflated Sharpe ratio (DSR) of each
new row counts every earlier attempt. The count starts at 124, the variants already
tried in [ML day trader results](../ml-daytrader-results.md), plus one for each row
here and one for the attempt itself. Rows are never edited or removed, and a rerun of the
same idea is a new row.

All rows are development-year results (2016-2022) unless the idea name says holdout.
Net bp is the mean `hold`-session hold return of the names entered each day, after the
universe half-spread and 1 bp slippage per side, averaged over entry days; for a
21-session hold it is a 21-session return, not a daily one. The interval is the
two-sided 98.75% moving-block bootstrap interval of that mean. The 3x column repeats
the mean at triple costs; excess bp is net minus the cost-free equal-weight benchmark.
A verdict of pass needs a positive lower interval end and a positive 3x mean. The test
years stay reserved. Column meanings are in `hft/ideas/harness.py`.

Sleeve rows (`signal = sleeve`, from `scripts/sleeve_search.py`) carry their own units in
each cell (bp/trade, bp/day, %/yr) and use the sleeve pass rule (mean daily difference to
holding > 0, every validation year positive at 3x costs, DSR > 0.5), not the rule above.

Known cost bias: bars are split- and dividend-adjusted, so early prices sit far below
the prices actually traded, and the half-cent spread floor computed from them is too
high (NVDA early in 2016 pays over 60 bp per side instead of about 1.6 bp). Costs are
therefore overstated for names with large later splits; the bias is pessimistic and
the floor is kept until the repository moves to unadjusted prices for costs.

| date | idea | signal | params | hold | n | net bp | 98.75% CI bp | positive share | 3x net bp | excess bp | Sharpe | DSR | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-21 | momentum development | momentum | lookback=252, skip=21, top=10 | 21 | 14670 | +189.4 | +30.9 to +352.3 | 0.63 | +174.7 | +40.8 | 0.93 | 0.36 (125 trials) | pass |
| 2026-12-21 | sleeve 7e5bd5300f44 intraday-m1-topall-default | sleeve | horizon=intraday, margin=1, top=all, params=default | 1 | 5405 | +5.7 bp/trade | 95%/day: -15.5 .. +7.7 bp | 0.52 | +1.6%/yr | -3.9 bp/day | -0.05 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve ac509589becc intraday-m1-topall-nl15-md400 | sleeve | horizon=intraday, margin=1, top=all, params=nl15-md400 | 1 | 5617 | -10.9 bp/trade | 95%/day: -17.3 .. +8.1 bp | 0.49 | -5.1%/yr | -4.6 bp/day | -0.04 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 68be0cdc6c93 intraday-m1-top5-default | sleeve | horizon=intraday, margin=1, top=5, params=default | 1 | 644 | -3.7 bp/trade | 95%/day: -15.7 .. +8.6 bp | 0.49 | +1.8%/yr | -3.6 bp/day | -0.02 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 4fd45f419a36 intraday-m1-top5-nl15-md400 | sleeve | horizon=intraday, margin=1, top=5, params=nl15-md400 | 1 | 589 | -9.5 bp/trade | 95%/day: -18.1 .. +8.3 bp | 0.52 | -5.4%/yr | -4.8 bp/day | 0.03 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve af93792f5c19 intraday-m1-top10-default | sleeve | horizon=intraday, margin=1, top=10, params=default | 1 | 1213 | -3.4 bp/trade | 95%/day: -16.1 .. +7.7 bp | 0.49 | +1.6%/yr | -4.2 bp/day | -0.06 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 0c41c25a5b4f intraday-m1-top10-nl15-md400 | sleeve | horizon=intraday, margin=1, top=10, params=nl15-md400 | 1 | 1106 | -10.9 bp/trade | 95%/day: -18.0 .. +7.9 bp | 0.50 | -5.7%/yr | -5.0 bp/day | -0.03 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 5d79f29a203d intraday-m1.5-topall-default | sleeve | horizon=intraday, margin=1.5, top=all, params=default | 1 | 4245 | +10.7 bp/trade | 95%/day: -14.4 .. +9.2 bp | 0.53 | +2.6%/yr | -2.7 bp/day | 0.19 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve e55f605af0fe intraday-m1.5-topall-nl15-md400 | sleeve | horizon=intraday, margin=1.5, top=all, params=nl15-md400 | 1 | 4578 | -13.0 bp/trade | 95%/day: -15.8 .. +8.2 bp | 0.49 | -1.7%/yr | -3.7 bp/day | -0.25 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve c76ca155160a intraday-m1.5-top5-default | sleeve | horizon=intraday, margin=1.5, top=5, params=default | 1 | 541 | +5.5 bp/trade | 95%/day: -15.6 .. +9.0 bp | 0.50 | +2.9%/yr | -3.3 bp/day | 0.10 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve c360ef129216 intraday-m1.5-top5-nl15-md400 | sleeve | horizon=intraday, margin=1.5, top=5, params=nl15-md400 | 1 | 497 | -13.1 bp/trade | 95%/day: -16.5 .. +8.5 bp | 0.51 | -2.0%/yr | -3.9 bp/day | -0.17 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 4fedd8d03e08 intraday-m1.5-top10-default | sleeve | horizon=intraday, margin=1.5, top=10, params=default | 1 | 1020 | +6.8 bp/trade | 95%/day: -15.2 .. +8.9 bp | 0.50 | +3.1%/yr | -3.2 bp/day | 0.15 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 970f9568b09a intraday-m1.5-top10-nl15-md400 | sleeve | horizon=intraday, margin=1.5, top=10, params=nl15-md400 | 1 | 921 | -16.4 bp/trade | 95%/day: -16.4 .. +8.3 bp | 0.48 | -1.6%/yr | -4.0 bp/day | -0.20 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 55c8abead22c intraday-m2-topall-default | sleeve | horizon=intraday, margin=2, top=all, params=default | 1 | 2750 | +3.7 bp/trade | 95%/day: -16.3 .. +8.8 bp | 0.53 | +2.7%/yr | -3.7 bp/day | -0.04 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve bd0dcfd46726 intraday-m2-topall-nl15-md400 | sleeve | horizon=intraday, margin=2, top=all, params=nl15-md400 | 1 | 3908 | -8.9 bp/trade | 95%/day: -14.5 .. +9.8 bp | 0.49 | -2.0%/yr | -2.3 bp/day | 0.21 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve ca66ef8eb4f2 intraday-m2-top5-default | sleeve | horizon=intraday, margin=2, top=5, params=default | 1 | 351 | +3.1 bp/trade | 95%/day: -16.5 .. +9.3 bp | 0.51 | +2.7%/yr | -3.6 bp/day | 0.04 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 3e33e8ee429c intraday-m2-top5-nl15-md400 | sleeve | horizon=intraday, margin=2, top=5, params=nl15-md400 | 1 | 440 | -13.4 bp/trade | 95%/day: -15.2 .. +10.0 bp | 0.50 | -1.3%/yr | -2.6 bp/day | 0.17 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 54856dbf16e4 intraday-m2-top10-default | sleeve | horizon=intraday, margin=2, top=10, params=default | 1 | 649 | +3.8 bp/trade | 95%/day: -16.3 .. +9.0 bp | 0.51 | +2.8%/yr | -3.6 bp/day | 0.04 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve c62da6b773fd intraday-m2-top10-nl15-md400 | sleeve | horizon=intraday, margin=2, top=10, params=nl15-md400 | 1 | 820 | -17.2 bp/trade | 95%/day: -15.1 .. +9.8 bp | 0.48 | -1.3%/yr | -2.6 bp/day | 0.22 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 12ebabbbfcae overnight-m1-topall-default | sleeve | horizon=overnight, margin=1, top=all, params=default | 1 | 14482 | -2.5 bp/trade | 95%/day: -11.3 .. +7.6 bp | 0.53 | -2.6%/yr | -2.0 bp/day | 0.22 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve acef0723bd9c overnight-m1-topall-nl15-md400 | sleeve | horizon=overnight, margin=1, top=all, params=nl15-md400 | 1 | 11939 | +3.0 bp/trade | 95%/day: -18.2 .. +6.0 bp | 0.52 | -1.8%/yr | -6.0 bp/day | -0.06 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve db4efa55bbf4 overnight-m1-top5-default | sleeve | horizon=overnight, margin=1, top=5, params=default | 1 | 1692 | +1.4 bp/trade | 95%/day: -12.1 .. +9.1 bp | 0.51 | +1.4%/yr | -1.7 bp/day | 0.05 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 31f5ca1aac39 overnight-m1-top5-nl15-md400 | sleeve | horizon=overnight, margin=1, top=5, params=nl15-md400 | 1 | 1545 | +4.2 bp/trade | 95%/day: -18.4 .. +7.1 bp | 0.51 | -1.1%/yr | -5.6 bp/day | -0.19 | 0.00 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 7905787292cb overnight-m1-top10-default | sleeve | horizon=overnight, margin=1, top=10, params=default | 1 | 3150 | -0.4 bp/trade | 95%/day: -11.3 .. +8.8 bp | 0.51 | -1.0%/yr | -1.4 bp/day | 0.24 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve bf0faa549186 overnight-m1-top10-nl15-md400 | sleeve | horizon=overnight, margin=1, top=10, params=nl15-md400 | 1 | 2807 | +7.3 bp/trade | 95%/day: -17.6 .. +7.3 bp | 0.53 | -1.7%/yr | -5.1 bp/day | 0.08 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve adaebfe4c423 overnight-m1.5-topall-default | sleeve | horizon=overnight, margin=1.5, top=all, params=default | 1 | 11838 | -0.1 bp/trade | 95%/day: -13.0 .. +5.5 bp | 0.54 | +1.8%/yr | -3.8 bp/day | 0.42 | 0.03 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 47194b8f9290 overnight-m1.5-topall-nl15-md400 | sleeve | horizon=overnight, margin=1.5, top=all, params=nl15-md400 | 1 | 9496 | +4.3 bp/trade | 95%/day: -13.9 .. +9.1 bp | 0.53 | -0.9%/yr | -2.6 bp/day | 0.49 | 0.04 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 1d008b13f61f overnight-m1.5-top5-default | sleeve | horizon=overnight, margin=1.5, top=5, params=default | 1 | 1438 | +3.2 bp/trade | 95%/day: -12.9 .. +7.3 bp | 0.52 | +6.7%/yr | -2.9 bp/day | 0.44 | 0.04 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve cf709ab90873 overnight-m1.5-top5-nl15-md400 | sleeve | horizon=overnight, margin=1.5, top=5, params=nl15-md400 | 1 | 1277 | +13.6 bp/trade | 95%/day: -13.4 .. +10.7 bp | 0.54 | -0.5%/yr | -1.5 bp/day | 0.56 | 0.06 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve bbd054d122f2 overnight-m1.5-top10-default | sleeve | horizon=overnight, margin=1.5, top=10, params=default | 1 | 2689 | +1.1 bp/trade | 95%/day: -12.8 .. +6.8 bp | 0.52 | +4.0%/yr | -3.0 bp/day | 0.47 | 0.04 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 4685fbc13ea0 overnight-m1.5-top10-nl15-md400 | sleeve | horizon=overnight, margin=1.5, top=10, params=nl15-md400 | 1 | 2284 | +12.8 bp/trade | 95%/day: -13.2 .. +10.3 bp | 0.54 | -1.9%/yr | -1.6 bp/day | 0.64 | 0.08 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve cdc832fd30fd overnight-m2-topall-default | sleeve | horizon=overnight, margin=2, top=all, params=default | 1 | 10005 | +2.1 bp/trade | 95%/day: -13.7 .. +5.0 bp | 0.54 | +0.5%/yr | -4.4 bp/day | 0.15 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 54fc37c8be8b overnight-m2-topall-nl15-md400 | sleeve | horizon=overnight, margin=2, top=all, params=nl15-md400 | 1 | 7710 | +2.8 bp/trade | 95%/day: -17.0 .. +6.4 bp | 0.53 | -0.4%/yr | -5.4 bp/day | 0.36 | 0.02 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve f6674fdb83c6 overnight-m2-top5-default | sleeve | horizon=overnight, margin=2, top=5, params=default | 1 | 1278 | +6.9 bp/trade | 95%/day: -13.0 .. +7.2 bp | 0.52 | +3.4%/yr | -3.0 bp/day | 0.22 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 7cffcf8e6fda overnight-m2-top5-nl15-md400 | sleeve | horizon=overnight, margin=2, top=5, params=nl15-md400 | 1 | 1024 | +7.6 bp/trade | 95%/day: -17.0 .. +7.2 bp | 0.53 | -0.9%/yr | -5.0 bp/day | 0.32 | 0.02 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve 57ba6c164297 overnight-m2-top10-default | sleeve | horizon=overnight, margin=2, top=10, params=default | 1 | 2379 | +2.4 bp/trade | 95%/day: -13.6 .. +6.0 bp | 0.53 | +0.9%/yr | -3.8 bp/day | 0.13 | 0.01 (161 trials) | fail (sleeve rule) |
| 2026-12-21 | sleeve d2005d415b18 overnight-m2-top10-nl15-md400 | sleeve | horizon=overnight, margin=2, top=10, params=nl15-md400 | 1 | 1872 | +7.7 bp/trade | 95%/day: -16.7 .. +7.1 bp | 0.53 | -0.7%/yr | -5.0 bp/day | 0.42 | 0.03 (161 trials) | fail (sleeve rule) |
