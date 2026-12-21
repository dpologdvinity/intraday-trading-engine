# Idea ledger

Every idea tried with `scripts/try_idea.py --record` is one row below, passes and
failures alike. The ledger exists for multiple-testing honesty: the more ideas are
tried, the more likely one looks good by luck, so the deflated Sharpe ratio (DSR) of each
new row counts every earlier attempt. The count starts at 124, the variants already
tried in [ML day trader results](../ml-daytrader-results.md), plus one for each row
here and one for the attempt itself. Rows are never edited or removed, and a rerun of the
same idea is a new row.

All rows are development-year results (2016-2022) unless the idea name says holdout.
Net bp is the mean return per entry day after the universe half-spread and 1 bp
slippage per side; the 3x column repeats it at triple costs; excess bp is net minus the
cost-free equal-weight benchmark. A verdict of pass needs a positive lower interval
end and a positive 3x mean. The test years stay reserved. Column meanings are in
`hft/ideas/harness.py`.

| date | idea | signal | params | hold | n | net bp | 95% CI bp | positive share | 3x net bp | excess bp | Sharpe | DSR | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-21 | momentum development | momentum | lookback=252, skip=21, top=10 | 21 | 14670 | +189.4 | +30.9 to +352.3 | 0.63 | +174.7 | +40.8 | 0.93 | 0.36 (125 trials) | pass |
