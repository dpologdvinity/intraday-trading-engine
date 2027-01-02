"""Family L2 commands: rankers on the survivorship-reduced all-US panel (issue #105).

Pre-registration docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md, plan
docs/plans/2027-01-02-l2-all-us-ranker.md. Commands, in order:

    fsds-extra   equity and share facts from data/fsds/raw (data/fsds/l2-extra/)
    build        panel bars, tiers, fundamentals, features and targets -> artifacts/l2-all-us
    coverage     rows, names, missing shares and FSDS join rates per year and tier (no returns)
    train        ridge and LightGBM walk-forward predictions (after coverage is committed)
    run          IC gate, books, trials and controls
    summarize    ledger and full deflated Sharpe, PBO over the 8 model variants

Nothing after 2022-12-30 is read: every bar file is sliced on load. `--record` is not offered
here; the controller records the 12 ledger rows once.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hft.ml import fsds
from hft.ml import l2_all_us as l2
from hft.ml.wave2 import write_json_atomic


def _log(message: str) -> None:
    """Timestamped progress line on stdout (the nohup log)."""
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


# fsds-extra ----------------------------------------------------------------------------


def fsds_extra(args: argparse.Namespace) -> int:
    """Stream every quarter's num.txt once and keep the equity and share facts of 10-Ks."""
    raw, out = args.fsds / "raw", args.fsds / "l2-extra"
    out.mkdir(parents=True, exist_ok=True)
    parts, counts = [], {}
    for quarter in fsds.quarter_names():
        path = raw / f"{quarter}.zip"
        sub = fsds.read_sub(path, quarter)
        adsh = sub["adsh"].combine_chunks()
        kept = [
            l2.select_extra(pa.Table.from_batches([batch]), adsh)
            for batch in fsds._num_blocks(path)
        ]
        table = pa.concat_tables(kept) if kept else None
        rows = 0 if table is None else table.num_rows
        counts[quarter] = rows
        if table is not None:
            parts.append(table)
        _log(f"{quarter}: {rows} extra facts")
    table = pa.concat_tables(parts)
    pq.write_table(table, out / "num-extra.parquet")
    write_json_atomic(
        out / "extract.json",
        {"quarters": counts, "rows": table.num_rows, "tags": list(l2.EXTRA_QTRS)},
        indent=1,
    )
    return 0


# build ---------------------------------------------------------------------------------

EXCLUDE_FLAGS = ("ticker_reuse_suspected", "type_unknown")
BAR_COLUMNS = ("date", "open", "close", "volume", "adjOpen", "adjHigh", "adjLow", "adjClose")
BAR_COLUMNS += ("splitFactor",)
MIN_NAMES_ON_SESSION = 100  # a calendar session needs bars of at least this many names
UNIVERSES = ("literal", "causal", "amend1", "amend1-causal")
TIERS = {"A": 1, "B": 2}
AMEND1_MIN_DOLLAR_VOLUME_B = 1e6  # Amendment 1 (tier B floor); tier A is unchanged
# (universe, tier) panels; an Amendment 1 tier A equals the pre-registered one, not rebuilt
PANELS = tuple(
    (u, c) for u in UNIVERSES for c in TIERS if not (u.startswith("amend1") and c == "A")
)


def select_symbols(manifest: dict, universe: dict) -> tuple[list[str], dict]:
    """Manifest names kept for L2 and the exclusion counts (a name may carry both flags;
    it is counted once under the first flag of `EXCLUDE_FLAGS` it has)."""
    kept, counts = [], {f: 0 for f in EXCLUDE_FLAGS} | {"not_in_universe": 0}
    for ticker in sorted(manifest["symbols"]):
        meta = universe.get(ticker)
        if meta is None or not meta.get("in_panel"):
            counts["not_in_universe"] += 1
            continue
        flag = next((f for f in EXCLUDE_FLAGS if f in meta.get("flags", [])), None)
        if flag:
            counts[flag] += 1
            continue
        kept.append(ticker)
    counts["both_flags"] = sum(
        1
        for t in manifest["symbols"]
        if t in universe and all(f in universe[t].get("flags", []) for f in EXCLUDE_FLAGS)
    )
    counts["manifest"] = len(manifest["symbols"])
    counts["kept"] = len(kept)
    return kept, counts


def _read_symbol(path: Path, cut: str) -> dict[str, np.ndarray]:
    """One file's bars up to `cut` (inclusive), zero-volume rows dropped."""
    table = pq.read_table(path, columns=list(BAR_COLUMNS))
    dates = np.array([str(d) for d in table["date"].to_pylist()], "U10")
    cols = {c: table[c].to_numpy(zero_copy_only=False).astype(float) for c in BAR_COLUMNS[1:]}
    keep = (dates <= cut) & np.isfinite(cols["volume"]) & (cols["volume"] > 0)
    keep &= np.isfinite(cols["adjOpen"]) & (cols["adjOpen"] > 0)
    return {"date": dates[keep]} | {c: v[keep] for c, v in cols.items()}


def load_panel(args: argparse.Namespace) -> tuple[l2.PanelBars, dict, dict]:
    """PanelBars of the kept names, the per-name metadata used later, and counts."""
    manifest = json.loads((args.panel / "manifest.json").read_text())
    universe = json.loads((args.panel / "universe.json").read_text())["symbols"]
    audit = json.loads((args.panel / "audit.json").read_text())["symbols"]
    symbols, counts = select_symbols(manifest, universe)
    series, cut_counts = {}, {"stale_tail_cut": 0, "delisting_cut": 0, "no_rows": 0}
    for ticker in symbols:
        meta, facts = universe[ticker], audit.get(ticker, {})
        cut = l2.LAST_DATE
        last_volume = facts.get("last_volume_date")
        if last_volume and last_volume < cut:
            cut = last_volume
            cut_counts["stale_tail_cut"] += 1
        delisted = meta.get("delisted_date")
        if delisted and delisted[:10] < cut:
            cut = delisted[:10]
            cut_counts["delisting_cut"] += 1
        rows = _read_symbol(args.panel / manifest["symbols"][ticker]["file"], cut)
        if not rows["date"].size:
            cut_counts["no_rows"] += 1
            continue
        series[ticker] = rows
    counts |= cut_counts
    all_dates, per = np.unique(
        np.concatenate([v["date"] for v in series.values()]), return_counts=True
    )
    dates = all_dates[per >= MIN_NAMES_ON_SESSION]
    counts["sessions"] = len(dates)
    counts["dropped_sparse_sessions"] = int((per < MIN_NAMES_ON_SESSION).sum())
    names = tuple(series)
    shape = (len(dates), len(names))
    arrays = {
        k: np.full(shape, np.nan, np.float32)
        for k in ("open", "high", "low", "close", "raw_open", "raw_close", "volume", "split")
    }
    source = {
        "open": "adjOpen",
        "high": "adjHigh",
        "low": "adjLow",
        "close": "adjClose",
        "raw_open": "open",
        "raw_close": "close",
        "volume": "volume",
        "split": "splitFactor",
    }
    off_calendar = 0
    for col, ticker in enumerate(names):
        rows = series[ticker]
        pos = np.searchsorted(dates, rows["date"])
        ok = (pos < len(dates)) & (dates[np.minimum(pos, len(dates) - 1)] == rows["date"])
        off_calendar += int((~ok).sum())
        for key, name in source.items():
            arrays[key][pos[ok], col] = rows[name][ok]
    counts["bars_off_calendar"] = off_calendar
    counts["symbols_with_rows"] = len(names)
    meta = {
        t: {"cik": universe[t].get("cik"), "delisted_date": universe[t].get("delisted_date")}
        for t in names
    }
    bars = l2.PanelBars(dates, names, **arrays)
    return bars, meta, counts


def save_bars(path: Path, bars: l2.PanelBars) -> None:
    """The panel bars as one uncompressed npz (git-ignored artifact)."""
    np.savez(
        path,
        dates=bars.dates,
        symbols=np.array(bars.symbols),
        **{
            k: getattr(bars, k)
            for k in ("open", "high", "low", "close", "raw_open", "raw_close", "volume", "split")
        },
    )


def read_bars(path: Path) -> l2.PanelBars:
    """Inverse of `save_bars`."""
    with np.load(path) as z:
        keys = ("open", "high", "low", "close", "raw_open", "raw_close", "volume", "split")
        return l2.PanelBars(
            z["dates"].astype("U10"), tuple(z["symbols"].tolist()), **{k: z[k] for k in keys}
        )


def fundamentals_matrices(args, bars: l2.PanelBars, meta: dict) -> tuple[dict, dict]:
    """(D, S) fundamentals of `l2.FUNDAMENTALS` and the per-name join facts."""
    sub, num = fsds.read_extracted(args.fsds)
    tables = fsds.fiscal_tables(fsds.annual_facts_by_cik(sub, num))
    extra_facts = l2.extras_by_accession(pq.read_table(args.fsds / "l2-extra/num-extra.parquet"))
    shape = bars.open.shape
    out = {k: np.full(shape, np.nan, np.float32) for k in l2.FUNDAMENTALS}
    raw_close = l2.ffill(bars.raw_close.astype(float))
    split_cum = l2.split_cumulative(bars.split)
    join = {"with_cik": 0, "with_table": 0, "ciks_shared": 0}
    has_cik = np.zeros(shape[1], bool)
    has_table = np.zeros(shape[1], bool)
    cik_users: dict[int, int] = {}
    for col, ticker in enumerate(bars.symbols):
        text = meta[ticker].get("cik")
        if not text:
            continue
        cik = int(text)
        has_cik[col] = True
        cik_users[cik] = cik_users.get(cik, 0) + 1
        years = tables.get(cik)
        if not years:
            continue
        has_table[col] = True
        extras = {y.accession: l2.year_extras(y, extra_facts.get(y.accession, [])) for y in years}
        columns = l2.fundamentals_columns(
            years, extras, bars.dates, raw_close[:, col], split_cum[:, col]
        )
        for k in l2.FUNDAMENTALS:
            out[k][:, col] = columns[k]
    join["with_cik"] = int(has_cik.sum())
    join["with_table"] = int(has_table.sum())
    join["ciks_shared"] = int(sum(1 for n in cik_users.values() if n > 1))
    join["fiscal_table_ciks"] = len(tables)
    return out, {"counts": join, "has_cik": has_cik, "has_table": has_table}


def panel_sessions(dates: np.ndarray) -> np.ndarray:
    """Panel rows: sessions with index % TRAIN_EVERY == 0 or a month's first session,
    from FIRST_TRAIN_YEAR."""
    years = dates.astype("U4").astype(int)
    months = l2.month_start_rows(dates, range(l2.FIRST_TRAIN_YEAR, 2023))
    keep = np.zeros(len(dates), bool)
    keep[np.arange(len(dates)) % l2.TRAIN_EVERY == 0] = True
    keep[months] = True
    keep &= years >= l2.FIRST_TRAIN_YEAR
    return np.flatnonzero(keep)


def _rank_cells(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(N,) per-row (rank - 1) / (n - 1) - 0.5 of finite values (0 for a single one)."""
    out = np.full(len(values), np.nan, np.float32)
    for a, b in l2.date_slices(rows):
        idx = np.flatnonzero(np.isfinite(values[a:b]))
        if idx.size == 1:
            out[a + idx] = 0.0
        elif idx.size:
            out[a + idx] = (l2.rankdata(values[a:b][idx]) - 1.0) / (idx.size - 1.0) - 0.5
    return out


def build(args: argparse.Namespace) -> int:
    """Bars, tiers, fundamentals and ranked features of the 4 panels (no returns)."""
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    bars, meta, counts = load_panel(args)
    _log(f"bars: {len(bars.dates)} sessions x {len(bars.symbols)} names {counts}")
    save_bars(args.out / "bars.npz", bars)
    has = np.isfinite(bars.open)
    dvol = l2.dollar_volume_median(bars)
    prev_close = l2.shift_down(l2.ffill(bars.raw_close.astype(float)))
    delist = [meta[t]["delisted_date"] for t in bars.symbols]
    to_delist = l2.sessions_to_delisting(bars.dates, delist)
    floor_b = {"amend1": AMEND1_MIN_DOLLAR_VOLUME_B, "amend1-causal": AMEND1_MIN_DOLLAR_VOLUME_B}
    tiers = {
        u: l2.tier_matrix(
            dvol,
            prev_close,
            has,
            None if u.endswith("causal") else to_delist,
            min_dollar_volume_b=floor_b.get(u),
        )
        for u in UNIVERSES
    }
    del to_delist, prev_close
    np.savez(args.out / "tiers.npz", **tiers)
    _log("tiers done")
    sessions = panel_sessions(bars.dates)
    panels = {}
    for universe, code in PANELS:
        r, c = np.nonzero(tiers[universe][sessions] == TIERS[code])
        panels[(universe, code)] = {
            "rows": sessions[r],
            "cols": c,
            "x": np.full((len(r), len(l2.FEATURES)), np.nan, np.float32),
            "missing": np.zeros(len(l2.FEATURES)),
        }
    rebal = l2.month_start_rows(bars.dates, l2.TEST_YEARS)
    rule_scores = {}

    def rank_into_panels(name: str, matrix: np.ndarray) -> None:
        k = l2.FEATURES.index(name)
        if name in ("accruals", "ret_126_skip21"):
            rule_scores["accruals" if name == "accruals" else "momentum"] = matrix[rebal]
        for panel in panels.values():
            values = matrix[panel["rows"], panel["cols"]].astype(float)
            panel["missing"][k] = float(np.mean(~np.isfinite(values))) if len(values) else 1.0
            panel["x"][:, k] = _rank_cells(values, panel["rows"])
        _log(f"feature {name} ranked")

    fundamentals, join = fundamentals_matrices(args, bars, meta)
    _log(f"fundamentals done {join['counts']}")
    for name in l2.FUNDAMENTALS:
        matrix = fundamentals.pop(name)
        rank_into_panels(name, matrix)
        rank_into_panels(f"{name}_chg", l2.one_year_change(matrix))
        del matrix
    # tier indexes from the trial tiers (spec Amendments 1 and 2: causal, tier-B $1M floor),
    # populated in every year and free of the look-ahead delisting rule
    for name, matrix in l2.price_features_iter(bars, tiers["amend1-causal"], dvol):
        rank_into_panels(name, matrix)
        del matrix
    np.savez(args.out / "rule-scores.npz", rows=rebal, **rule_scores)
    for (universe, code), panel in panels.items():
        np.savez(
            args.out / f"panel-{universe}-{code}.npz",
            rows=panel["rows"],
            cols=panel["cols"],
            x=panel["x"],
        )
    coverage = coverage_report(bars, tiers, panels, join, counts)
    write_json_atomic(args.out / "coverage.json", coverage, indent=1)
    _log(f"build done in {time.time() - start:.0f} s")
    return 0


def coverage_report(bars, tiers, panels, join, counts) -> dict:
    """Coverage before any return: counts, daily tier sizes, panel rows, missing shares and
    FSDS join rates per year and panel (missing shares and join rates for the literal and
    Amendment 1 universes; sessions sizes for every universe)."""
    years = bars.dates.astype("U4").astype(int)
    out: dict = {"counts": counts, "fsds": join["counts"], "features": list(l2.FEATURES)}
    per_year: dict = {}
    for universe, code in PANELS:
        tier = tiers[universe] == TIERS[code]
        daily = tier.sum(axis=1)
        panel = panels[(universe, code)]
        prow_years = years[panel["rows"]]
        for year in range(l2.FIRST_TRAIN_YEAR, 2023):
            on = years == year
            cell = per_year.setdefault(str(year), {}).setdefault(f"{universe}-{code}", {})
            cell["names_per_session"] = {
                "min": int(daily[on].min()),
                "mean": round(float(daily[on].mean()), 1),
                "max": int(daily[on].max()),
            }
            sel = prow_years == year
            cell["panel_rows"] = int(sel.sum())
            if universe in ("literal", "amend1") and len(panel["cols"][sel]):
                x = panel["x"][sel]
                cell["missing_share"] = {
                    f: round(float(np.mean(~np.isfinite(x[:, k]))), 4) if len(x) else None
                    for k, f in enumerate(l2.FEATURES)
                }
                cols = panel["cols"][sel]
                cell["fsds_join"] = {
                    "with_cik": round(float(join["has_cik"][cols].mean()), 4),
                    "with_fiscal_table": round(float(join["has_table"][cols].mean()), 4),
                    "with_accruals": round(
                        float(np.isfinite(x[:, l2.FEATURES.index("accruals")]).mean()), 4
                    ),
                }
    out["per_year"] = per_year
    out["panel_missing_share"] = {
        f"{u}-{c}": dict(zip(l2.FEATURES, p["missing"].round(4).tolist(), strict=True))
        for (u, c), p in panels.items()
    }
    return out


def coverage_tables(args: argparse.Namespace) -> int:
    """Print coverage.json as the markdown tables of the results doc (no returns)."""
    c = json.loads((args.out / "coverage.json").read_text())
    years = sorted(c["per_year"])
    print(
        "| Year | "
        + " | ".join(f"{u}-{t} names/session (min-max), panel rows" for u, t in PANELS)
        + " |"
    )
    print("| --- |" + " --- |" * len(PANELS))
    for y in years:
        cells = []
        for u, t in PANELS:
            v = c["per_year"][y][f"{u}-{t}"]
            n = v["names_per_session"]
            cells.append(f"{n['mean']:,.0f} ({n['min']:,}-{n['max']:,}), {v['panel_rows']:,}")
        print(f"| {y} | " + " | ".join(cells) + " |")
    print()
    for key in ("literal-A", "amend1-B", "literal-B"):
        print(f"FSDS join ({key}): share of panel rows with a CIK / a fiscal table / accruals")
        print("| Year | CIK | fiscal table | accruals | btm | issuance |")
        print("| --- | --- | --- | --- | --- | --- |")
        for y in years:
            v = c["per_year"][y].get(key, {})
            j = v.get("fsds_join")
            if not j:
                print(f"| {y} | - | - | - | - | - |")
                continue
            m = v["missing_share"]
            print(
                f"| {y} | {j['with_cik']:.1%} | {j['with_fiscal_table']:.1%} | "
                f"{j['with_accruals']:.1%} | {1 - m['btm']:.1%} | {1 - m['issuance']:.1%} |"
            )
        print()
    print("Missing share per feature over all panel rows 2010-2022")
    keys = [f"{u}-{t}" for u, t in PANELS]
    print("| Feature | " + " | ".join(keys) + " |")
    print("| --- |" + " --- |" * len(keys))
    for f in c["features"]:
        print(
            f"| {f} | " + " | ".join(f"{c['panel_missing_share'][k][f]:.1%}" for k in keys) + " |"
        )
    print()
    print("counts", json.dumps(c["counts"]))
    print("fsds", json.dumps(c["fsds"]))
    return 0


# targets and train ---------------------------------------------------------------------


def read_panel(out: Path, universe: str, code: str) -> dict[str, np.ndarray]:
    """One panel's rows, cols and ranked features (plus targets once written)."""
    with np.load(out / f"panel-{universe}-{code}.npz") as z:
        panel = {k: z[k] for k in z.files}
    path = out / f"targets-{universe}-{code}.npz"
    if path.exists():
        with np.load(path) as z:
            panel |= {k: z[k] for k in z.files}
    return panel


def _committed(args: argparse.Namespace) -> bool:
    """The coverage tables are committed (results doc tracked and clean) before returns."""
    import subprocess

    doc = "docs/l2-all-us-ranker-results.md"
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", doc],
        capture_output=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", doc],
        capture_output=True,
        text=True,
        check=False,
    )
    return tracked.returncode == 0 and not dirty.stdout.strip()


def targets(args: argparse.Namespace) -> int:
    """Forward returns (terminal -30%), tier excess and counts per panel; needs coverage
    committed first (`--force` skips the check only for tests on synthetic data)."""
    if not (args.force or _committed(args)):
        print("error: commit the coverage tables in the results doc before any return")
        return 2
    bars = read_bars(args.out / "bars.npz")
    fwd, exits = {}, {}
    for h in l2.HOLDS:
        fwd[h], exits[h] = l2.forward_returns_and_exits(bars, h)
    counts = {}
    for universe, code in PANELS:
        panel = read_panel(args.out, universe, code)
        rows, cols = panel["rows"], panel["cols"]
        saved = {}
        for h in l2.HOLDS:
            raw = fwd[h][rows, cols]
            mean = np.full(len(raw), np.nan)
            for a, b in l2.date_slices(rows):
                ok = np.isfinite(raw[a:b])
                if ok.any():
                    mean[a:b] = raw[a:b][ok].mean()
            saved[f"fwd{h}"] = raw.astype(np.float32)
            saved[f"exit{h}"] = exits[h][rows, cols]
            saved[f"ex{h}"] = (raw - mean).astype(np.float32)
            counts[f"{universe}-{code}-h{h}"] = int(np.isfinite(raw).sum())
        np.savez(args.out / f"targets-{universe}-{code}.npz", **saved)
    write_json_atomic(args.out / "targets.json", {"finite_targets": counts}, indent=1)
    _log(f"targets {counts}")
    return 0


MODELS = ("ridge", "lightgbm")


def _fit_predict(model: str, x_train, y_train, x_tests: list, threads: int) -> list:
    """Fit one model and score each test matrix."""
    if model == "ridge":
        beta = l2.fit_ridge(x_train, y_train)
        return [l2.predict_ridge(beta, x) for x in x_tests]
    booster = l2.fit_lightgbm(x_train, y_train, threads=threads)
    return [booster.predict(x, num_threads=threads) for x in x_tests]


# (trial universe, tier, look-ahead control universe): spec Amendments 1 and 2
TRAIN_SETS = (("causal", "A", "literal"), ("amend1-causal", "B", "amend1"))
MIN_TRAIN_ROWS = 1000  # fewer training rows than this: the year is not fitted (NaN scores)


def train(args: argparse.Namespace) -> int:
    """Walk-forward predictions for {ridge, lightgbm} x {63, 21} per trial panel (the causal
    universes of spec Amendments 1 and 2), plus the shuffled-target nulls at hold 63. Each
    model also scores its look-ahead control panel (the same tier with the pre-registered
    delisting-window rule). Writes predictions-<universe>-<tier>.npz and train.json."""
    bars_dates = np.load(args.out / "bars.npz")["dates"].astype("U10")
    years_of = bars_dates.astype("U4").astype(int)
    log: dict = {}
    for base, code, control in TRAIN_SETS:
        lit = read_panel(args.out, base, code)
        cau = read_panel(args.out, control, code)
        out = {base: {}, control: {}}
        for hold in l2.HOLDS:
            target = l2.date_centred_ranks(lit[f"fwd{hold}"], lit["rows"])
            nulls = {"": target}
            if hold == 63:
                nulls["shuffled-"] = l2.shuffle_within_dates(target, lit["rows"])
            for prefix, y in nulls.items():
                for model in MODELS:
                    name = f"{prefix}{model}-h{hold}"
                    preds = {
                        base: np.full(len(lit["rows"]), np.nan),
                        control: np.full(len(cau["rows"]), np.nan),
                    }
                    for year in l2.TEST_YEARS:
                        tr = l2.training_rows(
                            lit["rows"], bars_dates, year, hold=hold, exits=lit[f"exit{hold}"]
                        )
                        tr = tr[np.isfinite(y[tr])]
                        te_base = np.flatnonzero(years_of[lit["rows"]] == year)
                        te_ctrl = np.flatnonzero(years_of[cau["rows"]] == year)
                        entry = {"train_rows": int(tr.size)}
                        if tr.size >= MIN_TRAIN_ROWS and te_base.size:
                            scores = _fit_predict(
                                model,
                                lit["x"][tr],
                                y[tr],
                                [lit["x"][te_base], cau["x"][te_ctrl]],
                                args.threads,
                            )
                            preds[base][te_base] = scores[0]
                            preds[control][te_ctrl] = scores[1]
                            entry |= {
                                "train_sessions": int(np.unique(lit["rows"][tr]).size),
                                "last_train_date": str(bars_dates[lit["rows"][tr].max()]),
                                "first_test_date": str(bars_dates[lit["rows"][te_base].min()]),
                                "test_rows": int(te_base.size),
                            }
                        else:
                            entry["skipped"] = "too few training or test rows"
                        log.setdefault(f"{base}-{code}-{name}", {})[str(year)] = entry
                        _log(f"{base}-{code} {name} {year}: {entry}")
                    out[base][name] = preds[base].astype(np.float32)
                    out[control][name] = preds[control].astype(np.float32)
        for universe in (base, control):
            np.savez(args.out / f"predictions-{universe}-{code}.npz", **out[universe])
    write_json_atomic(args.out / "train.json", log, indent=1)
    return 0


# run -----------------------------------------------------------------------------------

METHOD = "l2_all_us"
EXPECTED = 12
UNIVERSE_NAME = {
    "literal": "us-all-l2-literal",
    "causal": "us-all-l2-causal",
    "amend1": "us-all-l2-amend1",
    "amend1-causal": "us-all-l2-amend1-causal",
}
UNIVERSE_OF = {v: k for k, v in UNIVERSE_NAME.items()}


def _trial_rows(codes: tuple[str, ...]) -> list[tuple[str, str, str, int, int | None, int | None]]:
    """`(name, score, tier, hold, top, band)` of the trials in `codes` (plan order)."""
    rows = []
    for model in ("ridge", "lightgbm"):
        for code in codes:
            for hold in l2.HOLDS:
                rows.append((f"l2-{model}-{code}-h{hold}", model, code, hold, None, None))
    for code in codes:
        rows.append((f"l2-accruals-top-decile-{code}-h63", "accruals", code, 63, None, None))
        rows.append((f"l2-accruals-top25-{code}-h63", "accruals", code, 63, 25, 75))
    return rows


def _control_rows(codes: tuple[str, ...]):
    rows = []
    for model in ("ridge", "lightgbm"):
        for code in codes:
            rows.append(
                (
                    f"control-shuffled-{model}-{code}-h63",
                    f"shuffled-{model}-h63",
                    code,
                    63,
                    None,
                    None,
                )
            )
    for code in codes:
        rows.append((f"control-tier-holding-{code}", "holding", code, 21, None, None))
        rows.append((f"control-momentum-126-21-{code}-h21", "momentum", code, 21, None, None))
    return rows


TRIAL_UNIVERSE = {"A": "causal", "B": "amend1-causal"}
LOOKAHEAD_UNIVERSE = {"A": "literal", "B": "amend1"}


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)`: the 12 trials (spec Amendments 1 and 2: causal universe, tier B with
    the $1M floor), then the controls (not trials).

    Config keys: `score` (a model prediction `<model>-h<hold>`, `shuffled-...`,
    `accruals`, `momentum` or `holding`), `tier`, `hold`, `top`/`band` (None = 10% / 30%),
    `universe`, `terminal`, `amendments`, `control`.
    """
    base = {"method": METHOD, "years": "2015-2022", "rebalance": "monthly", "series": "daily"}

    def config(name, score, code, hold, top, band, universe):
        key = score if score in ("accruals", "momentum", "holding") else f"{score}-h{hold}"
        if score.startswith("shuffled-"):
            key = score
        out = base | {"rule": name, "score": key, "tier": code, "hold": hold, "top": top}
        out |= {"band": band, "universe": UNIVERSE_NAME[universe], "terminal": l2.TERMINAL}
        return out | {"amendments": "1" if code == "A" else "1,2"}

    trials = [(r[0], config(*r, TRIAL_UNIVERSE[r[2]])) for r in _trial_rows(tuple(TIERS))]
    plan = list(trials)
    for row in _control_rows(tuple(TIERS)):
        plan.append((row[0], config(*row, TRIAL_UNIVERSE[row[2]]) | {"control": True}))
    for name, cfg in trials:
        for terminal in (-0.55, -1.0):
            tag = f"control-terminal{int(terminal * 100)}-{name}"
            plan.append((tag, cfg | {"rule": tag, "terminal": terminal, "control": True}))
        tag = f"control-lookahead-{name}"
        other = UNIVERSE_NAME[LOOKAHEAD_UNIVERSE[cfg["tier"]]]
        plan.append((tag, cfg | {"rule": tag, "universe": other, "control": True}))
    return plan


class Context:
    """Inputs shared by every variant (loaded once)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.bars = read_bars(args.out / "bars.npz")
        with np.load(args.out / "tiers.npz") as z:
            self.tiers = {u: z[u] for u in UNIVERSES}
        with np.load(args.out / "rule-scores.npz") as z:
            self.rule_rows = z["rows"]
            self.rule = {"accruals": z["accruals"], "momentum": z["momentum"]}
        self.rebalances = l2.month_start_rows(self.bars.dates, l2.TEST_YEARS)
        if not np.array_equal(self.rebalances, self.rule_rows):
            raise SystemExit("error: rebalance rows differ from the saved rule scores")
        self.tradable = np.isfinite(self.bars.open)
        self.end_row = len(self.bars.dates) - 1
        self.panels = {key: read_panel(args.out, *key) for key in PANELS}
        self.preds = {}
        for base, code, control in TRAIN_SETS:
            for key in ((base, code), (control, code)):
                with np.load(args.out / "predictions-{}-{}.npz".format(*key)) as z:
                    self.preds[key] = {k: z[k] for k in z.files}
        self._marks: dict[float, np.ndarray] = {}
        self._costs: dict[tuple[str, float], np.ndarray] = {}
        self._bench: dict[tuple[str, str, float], l2.BookResult] = {}

    def marks(self, terminal: float) -> np.ndarray:
        if terminal not in self._marks:
            self._marks = {terminal: l2.mark_returns(self.bars, terminal)}  # keep one
        return self._marks[terminal]

    def costs(self, code: str, multiple: float) -> np.ndarray:
        key = (code, multiple)
        if key not in self._costs:
            self._costs[key] = l2.cost_matrix(self.bars, code, multiple)
        return self._costs[key]

    def score(self, universe: str, code: str, key: str) -> np.ndarray:
        """(D, S) score on the rebalance rows (NaN elsewhere and outside the tier)."""
        shape = self.bars.open.shape
        out = np.full(shape, np.nan)
        tier = self.tiers[universe][self.rebalances] == TIERS[code]
        if key in ("accruals", "momentum"):
            values = self.rule[key].astype(float)
            values = -values if key == "accruals" else values
            out[self.rebalances] = np.where(tier, values, np.nan)
        elif key == "holding":
            out[self.rebalances] = np.where(tier, 1.0, np.nan)
        else:
            panel, pred = self.panels[(universe, code)], self.preds[(universe, code)][key]
            out[panel["rows"], panel["cols"]] = pred
            keep = np.zeros(shape[0], bool)
            keep[self.rebalances] = True
            out[~keep] = np.nan
        return out

    def book(self, score, code, terminal, multiple, hold, top, band, hold_all=False):
        return l2.simulate_book(
            score,
            self.tradable,
            self.marks(terminal),
            self.costs(code, multiple),
            self.rebalances,
            self.bars.last_row,
            hold_periods=max(1, hold // 21),
            end_row=self.end_row,
            top=top,
            band=band,
            hold_all=hold_all,
        )

    def benchmark(self, universe: str, code: str, terminal: float) -> l2.BookResult:
        key = (universe, code, terminal)
        if key not in self._bench:
            score = self.score(universe, code, "holding")
            self._bench[key] = self.book(score, code, terminal, 0.0, 21, None, None, True)
        return self._bench[key]


def _folds(ctx: Context, net: l2.BookResult, net3: l2.BookResult, bench: l2.BookResult):
    """Yearly FoldResults, the pooled daily series and dates. A day is active when the
    tier holding has names (so a year without tier names is a zero-active fold)."""
    from hft.ml.wave2 import FoldResult

    dates = ctx.bars.dates[net.rows]
    years = dates.astype("U4").astype(int)
    trades = [t for t in net.trades if t[0] >= 0]
    entry_years = np.array([int(ctx.bars.dates[t[0]][:4]) for t in trades])
    values = np.array([t[3] for t in trades])
    folds = {}
    for year in l2.TEST_YEARS:
        on = years == year
        folds[year] = FoldResult(
            daily=net.daily[on],
            holding=bench.daily[on],
            trades=values[entry_years == year] if len(values) else np.empty(0),
            net_3x=net3.daily[on],
            active=bench.invested[on] > 0,
        )
    return folds, net.daily, dates


def gate_key(config: dict) -> str | None:
    """The `ic-gate.json` key of a model variant (None for rules and holding): the
    universe its model was trained on, the prediction key and the tier."""
    if config["score"] in ("accruals", "momentum", "holding"):
        return None
    return f"{TRIAL_UNIVERSE[config['tier']]}:{config['score']}-{config['tier']}"


def apply_gate(summary: dict, gate: dict | None) -> dict:
    """Record the IC gate on a variant summary; a failed gate forces `passed` False and the
    verdict "IC gate fail" (the book's own rule result stays in `portfolio_passed`)."""
    summary["ic_gate"] = gate
    summary["portfolio_passed"] = summary["passed"]
    if gate is not None and not gate["gate_passed"]:
        summary["passed"] = False
        summary["verdict"] = "IC gate fail"
    return summary


def run(args: argparse.Namespace) -> int:
    """IC gates, then every trial and control book; writes ic-gate.json and variants."""
    from hft.ml.wave2 import variant_id, write_variant

    ctx = Context(args)
    dates = ctx.bars.dates
    gates: dict = {}
    for universe, code in ((u, c) for u, c, _ in TRAIN_SETS):
        panel = ctx.panels[(universe, code)]
        years = dates[panel["rows"]].astype("U4").astype(int)
        test = np.isin(years, l2.TEST_YEARS)
        for key, pred in ctx.preds[(universe, code)].items():
            hold = int(key.rsplit("-h", 1)[1])
            gates[f"{universe}:{key}-{code}"] = l2.ic_gate(
                pred[test], panel[f"ex{hold}"][test], dates[panel["rows"][test]]
            )
        for rule in ("accruals", "momentum"):
            matrix = np.full(ctx.bars.open.shape, np.nan)
            matrix[ctx.rebalances] = ctx.rule[rule]
            values = matrix[panel["rows"], panel["cols"]]
            values = -values if rule == "accruals" else values
            sel = test & np.isfinite(values)
            hold = 63 if rule == "accruals" else 21
            gates[f"{universe}:{rule}-rule-{code} (rebalance rows)"] = l2.ic_gate(
                values[sel], panel[f"ex{hold}"][sel], dates[panel["rows"][sel]]
            )
    write_json_atomic(args.out / "ic-gate.json", gates, indent=1)
    for name, gate in gates.items():
        _log(f"IC {name}: mean {gate['mean']:+.4f} t {gate['t_stat']} gate {gate['gate_passed']}")
    plan = variant_plan()
    if args.only:
        plan = [(n, c) for n, c in plan if n in set(args.only)]
    for name, config in plan:
        vid = variant_id(config)
        if (args.out / vid / "summary.json").exists() and not args.overwrite:
            _log(f"{name}: already scored ({vid}); skipped")
            continue
        key = gate_key(config)  # checked before anything is written
        gate = gates.get(key) if key else None
        if key and gate is None:
            raise SystemExit(f"error: no IC gate {key} for model variant {name}")
        universe = UNIVERSE_OF[config["universe"]]
        code, hold, terminal = config["tier"], config["hold"], config["terminal"]
        score = ctx.score(universe, code, config["score"])
        hold_all = config["score"] == "holding"
        top, band = config["top"], config["band"]
        net = ctx.book(score, code, terminal, 1.0, hold, top, band, hold_all)
        net3 = ctx.book(score, code, terminal, 3.0, hold, top, band, hold_all)
        bench = ctx.benchmark(universe, code, terminal)
        folds, daily, series_dates = _folds(ctx, net, net3, bench)
        summary = write_variant(
            args.out, name, config, folds, daily, series_dates, hold=1, per_fold_3x=False
        )
        apply_gate(summary, gate)
        held = [n for n in net.names if n > 0]
        summary["names_per_rebalance"] = float(np.mean(held)) if held else 0.0
        summary["rebalances_with_names"] = len(held)
        summary["turnover_per_rebalance"] = float(np.mean(net.turnover)) if net.turnover else 0.0
        summary["benchmark_net_bp"] = float(bench.daily.mean() * 1e4)
        write_json_atomic(args.out / vid / "summary.json", summary, indent=2)
        _log(
            f"{name} trades={summary['trades']} net={summary['net_bp']:+.2f}bp/d "
            f"excess={summary['excess_bp']:+.2f} ci=[{summary['ci_low'] * 1e4:+.2f}, "
            f"{summary['ci_high'] * 1e4:+.2f}] 3x={summary['net_bp_3x']:+.2f} "
            f"sharpe={summary['sharpe']:.2f} names={summary['names_per_rebalance']:.0f} "
            f"passed={summary['passed']}"
        )
    return 0


# summarize -----------------------------------------------------------------------------


def _model_trial(config: dict) -> bool:
    return config["score"] not in ("accruals", "momentum", "holding")


def summarize(args: argparse.Namespace) -> int:
    """Score the 12 trials with `wave2_summarize(dsr="full")` (ledger DSR at ledger trials +
    12 and the full DSR) in `out/summary-trials/` (symlinks to the plan's variant folders),
    add the PBO over the 8 model trials and the IC gate, and write comparison.json.

    The verdict in comparison.json is authoritative (the pre-registered rule: pass, ledger
    DSR >= 0.9 and PBO over the 8 model trials < 0.5; "IC gate fail" where forced). It is
    also written into each trial's summary.json as `verdict`, which the ledger row prints.
    The harness's own `candidate` flag (full DSR, PBO over all 12) is informational.

    `--record PATH` appends the 12 trial rows to the ledger at PATH once (controls never;
    a rerun adds nothing). The controller runs it once; a rerun after recording prints DSRs
    at a trial count that includes this family's own rows.
    """
    from hft.ml.rl_train import pbo
    from hft.ml.wave2 import pbo_matrix, variant_id, wave2_summarize

    folder = args.out / "summary-trials"
    folder.mkdir(exist_ok=True)
    for link in folder.iterdir():
        if link.is_symlink():
            link.unlink()
    rows, trial_ids, model_ids = [], [], []
    for name, config in variant_plan():
        vid = variant_id(config)
        if not (args.out / vid / "summary.json").exists():
            continue
        is_trial = not config.get("control")
        (folder / vid).symlink_to(Path("..") / vid)
        if is_trial:
            trial_ids.append(vid)
            if _model_trial(config):
                model_ids.append(vid)
    kwargs = {"method": METHOD, "expected": EXPECTED, "pbo_per_session": True}
    if getattr(args, "record", None) is not None:
        if len(trial_ids) != EXPECTED:
            raise SystemExit(f"error: {len(trial_ids)} trial variants scored, need {EXPECTED}")
        # wave2_summarize appends one row per trial variant of `folder` (controls never),
        # skips ids already in the ledger, and computes the DSR at the ledger's current
        # trial count + 12 right before writing
        kwargs |= {"ledger": args.record, "record": True}
    result = wave2_summarize(folder, dsr="full", **kwargs)
    pbo8 = None
    if len(model_ids) == 8:
        matrix = pbo_matrix(folder, model_ids, per_session=True)
        if len(matrix) >= 16:
            pbo8 = float(pbo(matrix, blocks=16, nan_aware=True))
    for vid, s in result["variants"].items():
        gate = s.get("ic_gate")
        ledger_dsr = s["deflated_sharpe"]
        candidate = bool(s["passed"] and ledger_dsr >= 0.9 and pbo8 is not None and pbo8 < 0.5)
        if s.get("verdict") == "IC gate fail":
            verdict = "IC gate fail"
        elif candidate:
            verdict = "candidate"
        elif s["passed"]:
            verdict = "pass below the gate"
        else:
            verdict = "fail"
        rows.append(
            {
                "name": s["name"],
                "id": vid,
                "trades": s["trades"],
                "net_bp_day": s["net_bp"],
                "excess_bp_day": s["excess_bp"],
                "ci_low_bp": s["ci_low"] * 1e4,
                "ci_high_bp": s["ci_high"] * 1e4,
                "net_bp_3x": s["net_bp_3x"],
                "sharpe": s["mean_sharpe"],
                "dsr_ledger": ledger_dsr,
                "dsr_full": s.get("deflated_sharpe_full"),
                "ic_mean": None if gate is None else gate["mean"],
                "ic_t": None if gate is None else gate["t_stat"],
                "ic_gate": None if gate is None else gate["gate_passed"],
                "portfolio_passed": s.get("portfolio_passed", s["passed"]),
                "names": s.get("names_per_rebalance"),
                "per_trade_bp": s["per_trade"] * 1e4,
                "fold_excess_bp_day": s["fold_excess_bp"],
                "verdict": verdict,
            }
        )
    order = {name: i for i, (name, _) in enumerate(variant_plan())}
    rows.sort(key=lambda r: order.get(r["name"], 0))
    controls = []
    for c in result.get("controls", []):
        summary = json.loads((args.out / c["id"] / "summary.json").read_text())
        controls.append(
            {
                "name": c["name"],
                "excess_bp_day": summary["excess_bp"],
                "ci_low_bp": summary["ci_low"] * 1e4,
                "ci_high_bp": summary["ci_high"] * 1e4,
                "net_bp_day": summary["net_bp"],
                "sharpe": summary["mean_sharpe"],
                "passed": summary["passed"],
                "names": summary.get("names_per_rebalance"),
            }
        )
    controls.sort(key=lambda r: order.get(r["name"], 0))
    report = {
        "trials": result["trials"],
        "complete": result["complete"],
        "pbo_12": result["pbo"],
        "pbo_8_models": pbo8,
        "rows": rows,
        "controls": controls,
    }
    write_json_atomic(args.out / "comparison.json", report, indent=2)
    for r in rows:
        path = args.out / r["id"] / "summary.json"
        summary = json.loads(path.read_text())
        summary["verdict"] = r["verdict"]
        write_json_atomic(path, summary, indent=2)
    head = (
        f"{'name':<40}{'trades':>7}{'net':>7}{'excess':>8}{'CI low':>8}{'CI high':>8}"
        f"{'3x':>7}{'Sh':>6}{'DSR':>6}{'DSRf':>6}{'IC':>8}{'t':>6} verdict"
    )
    print(head)
    for r in rows:
        full = float("nan") if r["dsr_full"] is None else r["dsr_full"]
        ic = float("nan") if r["ic_mean"] is None else r["ic_mean"]
        t = float("nan") if r["ic_t"] is None else float(r["ic_t"])
        print(
            f"{r['name']:<40}{r['trades']:>7}{r['net_bp_day']:>+7.2f}{r['excess_bp_day']:>+8.2f}"
            f"{r['ci_low_bp']:>+8.2f}{r['ci_high_bp']:>+8.2f}{r['net_bp_3x']:>+7.2f}"
            f"{r['sharpe']:>6.2f}{r['dsr_ledger']:>6.2f}{full:>6.2f}{ic:>+8.4f}{t:>6.2f} "
            f"{r['verdict']}"
        )
    print(f"trials={result['trials']} pbo_8_models={pbo8} pbo_12={result['pbo']}")
    for c in controls:
        print(
            f"  {c['name']:<58} excess {c['excess_bp_day']:+.2f} "
            f"[{c['ci_low_bp']:+.2f}, {c['ci_high_bp']:+.2f}] sharpe {c['sharpe']:.2f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for every command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel", type=Path, default=ROOT / "data/us-all")
    parser.add_argument("--fsds", type=Path, default=ROOT / "data/fsds")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/l2-all-us")
    parser.add_argument("--threads", type=int, default=8)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fsds-extra").set_defaults(func=fsds_extra)
    sub.add_parser("build").set_defaults(func=build)
    sub.add_parser("coverage").set_defaults(func=coverage_tables)
    t = sub.add_parser("targets")
    t.add_argument("--force", action="store_true", help="skip the committed-coverage check")
    t.set_defaults(func=targets)
    sub.add_parser("train").set_defaults(func=train)
    r = sub.add_parser("run")
    r.add_argument("--only", nargs="*", help="score only these variant names")
    r.add_argument("--overwrite", action="store_true")
    r.set_defaults(func=run)
    m = sub.add_parser("summarize")
    m.add_argument("--record", type=Path, help="append the 12 trial rows to this ledger")
    m.set_defaults(func=summarize)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
