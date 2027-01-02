"""Tests for scripts/insider_purchases.py (synthetic tables and bars, no data/ or network)."""

import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from test_earnings_broad import SYMBOLS, _bars, _filings, _ns, _sessions

from hft.ideas.harness import PRIOR_TRIALS
from hft.ml.insider import EVENT_SCHEMA, TRADE_SCHEMA

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "insider_purchases.py"
spec = importlib.util.spec_from_file_location("insider_purchases", SCRIPT)
insider_purchases = importlib.util.module_from_spec(spec)
sys.modules["insider_purchases"] = insider_purchases
spec.loader.exec_module(insider_purchases)

MONTHS = ("2016-02", "2016-04", "2016-06", "2016-08", "2016-10", "2016-12", "2017-02")


def _tables(tmp_path, drop_acceptance: int = 0, extra=(), no_cache_symbols=()):
    """Write events/trades parquet; returns the Form 4 filings table.

    One purchase per symbol per month in MONTHS (owners 100+i and 200+i, a few have sales
    only), 2013-2015 history in January so owners are classifiable and opportunistic.
    The first `drop_acceptance` purchase filings get no acceptance record. `extra` rows are
    (symbol, filing_date, accepted) purchase events, with an acceptance record if accepted, and
    symbols in `no_cache_symbols` have no Form 4 rows at all.
    """
    root = tmp_path / "insider"
    root.mkdir(parents=True)
    events, trades, form4 = [], [], []
    for i, symbol in enumerate(SYMBOLS):
        cik = i + 1
        for year in (2013, 2014, 2015):
            trades.append(
                (f"H-{symbol}-{year}", cik, 100 + i, "P", f"{year}-01-15", f"{year}-01-16", True)
            )
        for k, month in enumerate(MONTHS):
            acc = f"{symbol}-{month}"
            sale = k % 3 == 2
            value = 50_000.0 if k % 2 else 150_000.0
            events.append(
                {
                    "accession": acc,
                    "issuer_cik": cik,
                    "filing_date": f"{month}-10",
                    "document_type": "4",
                    "owners": [100 + i, 200 + i],
                    "all_owners": [100 + i, 200 + i],
                    "purchase_value": 0.0 if sale else value,
                    "has_purchase": not sale,
                    "has_sale": sale,
                }
            )
            if not sale:
                trades.append((acc, cik, 100 + i, "P", f"{month}-08", f"{month}-10", True))
            form4.append((symbol, acc, "4", _ns(f"{month}-10T12:00:00")))
    for k, (symbol, filed, accepted) in enumerate(extra):
        cik = SYMBOLS.index(symbol) + 1
        events.append(
            {
                "accession": f"X-{symbol}-{k}",
                "issuer_cik": cik,
                "filing_date": filed,
                "document_type": "4",
                "owners": [100 + cik - 1],
                "all_owners": [100 + cik - 1],
                "purchase_value": 1000.0,
                "has_purchase": True,
                "has_sale": False,
            }
        )
        if accepted:
            form4.append((symbol, f"X-{symbol}-{k}", "4", _ns(f"{filed}T12:00:00")))
    purchase_accs = [e["accession"] for e in events if e["has_purchase"]]
    dropped = set(purchase_accs[:drop_acceptance])
    form4 = [r for r in form4 if r[1] not in dropped and r[0] not in no_cache_symbols]
    pq.write_table(pa.Table.from_pylist(events, schema=EVENT_SCHEMA), root / "events.parquet")
    names = (
        "accession", "issuer_cik", "owner_cik", "code", "trans_date", "filing_date", "qualifying"
    )  # fmt: skip
    pq.write_table(
        pa.Table.from_pylist([dict(zip(names, t, strict=True)) for t in trades], TRADE_SCHEMA),
        root / "trades.parquet",
    )
    filings = _filings(form4)
    ciks = {s: i + 1 for i, s in enumerate(SYMBOLS)}
    (root / "issuers.json").write_text(json.dumps(ciks))
    rows = filings.to_pylist()
    for row in rows:
        row["cik"] = ciks[row["symbol"]]
    return root, pa.Table.from_pylist(rows, schema=filings.schema)


def _setup(monkeypatch, tmp_path, drop_acceptance: int = 0, **kwargs):
    root, filings = _tables(tmp_path, drop_acceptance, **kwargs)
    sessions = _sessions()
    bars = _bars(sessions)
    monkeypatch.setattr(insider_purchases, "load_bars", lambda r, s, split: bars)
    monkeypatch.setattr(insider_purchases, "resolve_sessions", lambda cal, r, b: sessions)
    monkeypatch.setattr(insider_purchases, "read_filings", lambda r, name: filings)
    earnings = root.parent / "earnings"
    earnings.mkdir()
    (earnings / insider_purchases.FORM4_FILE).write_bytes(b"synthetic acceptance cache")
    symbols = root.parent / "symbols.txt"
    symbols.write_text("\n".join(SYMBOLS) + "\n")
    out = root.parent / "out"
    common = [
        "--symbols-file",
        str(symbols),
        "--insider-root",
        str(root),
        "--earnings-root",
        str(earnings),
    ]
    return common, out


def test_counts_verdict_stop_above_one_percent(monkeypatch, tmp_path, capsys):
    common, out = _setup(monkeypatch, tmp_path, drop_acceptance=1)  # 1 of 30 > 1%
    monkeypatch.setattr(
        insider_purchases,
        "load_bars",
        lambda *a: (_ for _ in ()).throw(AssertionError("counts must not load bars")),
    )
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    report = json.loads((out / "counts.json").read_text())
    assert report["verdict"] == "STOP" and report["missing_acceptance"] == 1
    assert report["events_per_year"] == {"2016": 24, "2017": 6}
    assert report["issuers"] == 6 and set(report["routine"]) >= {"opportunistic"}
    assert report["purchase_value_quantiles"]["max"] == 150_000.0
    assert "verdict=STOP" in capsys.readouterr().out
    common, out = _setup(monkeypatch, tmp_path / "ok")
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    assert json.loads((out / "counts.json").read_text())["verdict"] == "OK"


def _run(monkeypatch, tmp_path):
    common, out = _setup(monkeypatch, tmp_path)
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    args = ["run", *common, "--out", str(out), "--calendar-root", str(tmp_path)]
    return args, out


def test_run_writes_eight_variants_and_two_controls_on_synthetic_data(monkeypatch, tmp_path):
    args, out = _run(monkeypatch, tmp_path)
    assert insider_purchases.main(args) == 0
    configs = [json.loads(p.read_text()) for p in sorted(out.glob("*/config.json"))]
    assert len(configs) == 10
    pairs = {(c["rule"], c["hold"]) for c in configs if not c.get("control")}
    assert pairs == {(r, h) for r in ("A", "B", "C-value", "C-cluster") for h in (21, 63)}
    assert all(c == {"method": "insider", "universe": "broad", **c} for c in configs)
    controls = {c["rule"] for c in configs if c.get("control") is True}
    assert controls == {"any4", "sales"}
    assert all(c["hold"] == 21 for c in configs if c.get("control"))
    counters = json.loads((out / "counters.json").read_text())
    assert {"events", "any4", "sales"} <= set(counters)
    assert counters["any4"]["qualifying"] > 0 and counters["sales"]["qualifying"] > 0
    assert counters["events"]["qualifying"] > 0
    assert counters["events"]["missing_acceptance"] == 0
    assert counters["filings_before_first_filing_excluded"] == 0


def test_run_refuses_when_counts_say_stop(monkeypatch, tmp_path, capsys):
    common, out = _setup(monkeypatch, tmp_path, drop_acceptance=1)
    args = ["run", *common, "--out", str(out)]
    assert insider_purchases.main(args) == 2  # counts.json missing
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    assert insider_purchases.main(args) == 2  # verdict STOP
    assert "verdict" in capsys.readouterr().out
    assert not list(out.glob("*/config.json")) and not (out / "counters.json").exists()


def test_summarize_excludes_controls(monkeypatch, tmp_path, capsys):
    args, out = _run(monkeypatch, tmp_path)
    assert insider_purchases.main(args) == 0
    ledger = tmp_path / "ledger.md"
    ledger.write_text("")
    code = insider_purchases.main(
        ["summarize", "--out", str(out), "--expected", "8", "--record", str(ledger)]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trials"] == PRIOR_TRIALS + 8 and len(summary["variants"]) == 8
    assert len(summary["controls"]) == 2
    assert ledger.read_text().count("| insider ") == 8
    assert "Controls (not trials)" in capsys.readouterr().out


def _counts_report(monkeypatch, tmp_path, **kwargs):
    common, out = _setup(monkeypatch, tmp_path, **kwargs)
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    return json.loads((out / "counts.json").read_text())


def test_verdict_boundary_one_percent(monkeypatch, tmp_path):
    for n, (missing, verdict) in enumerate(((1, "OK"), (2, "STOP"))):
        extra = tuple(("A", "2016-03-01", k >= missing) for k in range(70))
        report = _counts_report(monkeypatch, tmp_path / str(n), extra=extra)
        assert report["qualifying_after_issuer_map"] == 100
        assert report["missing_acceptance"] == missing and report["verdict"] == verdict


def test_pre_first_filing_history_is_not_missing(monkeypatch, tmp_path):
    extra = (("A", "2014-05-01", False), ("B", "2015-06-01", False))
    report = _counts_report(monkeypatch, tmp_path, extra=extra)
    assert report["verdict"] == "OK" and report["missing_acceptance"] == 0
    assert report["history_filings_before_first_filing"] == 2
    assert report["qualifying_after_issuer_map"] == 30


def test_routine_counts_cover_in_window_filings_only(monkeypatch, tmp_path):
    base = _counts_report(monkeypatch, tmp_path / "base")["routine"]
    extra = (("A", "2014-05-01", False), ("B", "2015-06-01", False))
    report = _counts_report(monkeypatch, tmp_path / "hist", extra=extra)
    assert report["history_filings_before_first_filing"] == 2
    assert report["routine"] == base


def test_mapped_issuer_without_cache_rows_counts_as_missing(monkeypatch, tmp_path):
    report = _counts_report(monkeypatch, tmp_path, no_cache_symbols=("A",))
    assert report["verdict"] == "STOP" and report["missing_acceptance"] == 5
    assert report["qualifying_after_issuer_map"] == 30


def test_run_refuses_when_input_hashes_changed(monkeypatch, tmp_path, capsys):
    common, out = _setup(monkeypatch, tmp_path)
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    earnings = Path(common[common.index("--earnings-root") + 1])
    (earnings / insider_purchases.FORM4_FILE).write_bytes(b"changed")
    assert insider_purchases.main(["run", *common, "--out", str(out)]) == 2
    assert "different" in capsys.readouterr().out
    assert not list(out.glob("*/config.json"))


def test_run_refuses_when_issuers_or_symbols_changed(monkeypatch, tmp_path, capsys):
    common, out = _setup(monkeypatch, tmp_path)
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    root = Path(common[common.index("--insider-root") + 1])
    issuers = root / "issuers.json"
    saved = issuers.read_text()
    issuers.write_text(json.dumps({**json.loads(saved), "A": 99}))
    assert insider_purchases.main(["run", *common, "--out", str(out)]) == 2
    assert "different" in capsys.readouterr().out
    issuers.write_text(saved)
    symbols = Path(common[common.index("--symbols-file") + 1])
    symbols.write_text(symbols.read_text() + "ZZZ\n")
    assert insider_purchases.main(["run", *common, "--out", str(out)]) == 2
    assert "different" in capsys.readouterr().out
    assert not list(out.glob("*/config.json"))


def test_run_passes_the_variant_hold_to_evaluate_and_write(monkeypatch, tmp_path):
    args, _ = _run(monkeypatch, tmp_path)
    holds_eval, holds_write = [], []
    real_eval, real_write = insider_purchases.evaluate_variant, insider_purchases.write_variant

    def spy_eval(bars, spreads, picks, *, hold):
        holds_eval.append(hold)
        return real_eval(bars, spreads, picks, hold=hold)

    def spy_write(out_dir, name, config, folds, daily, dates, *, hold, per_fold_3x):
        assert hold == config["hold"] and per_fold_3x is False
        holds_write.append((config["hold"], hold))
        return real_write(out_dir, name, config, folds, daily, dates, hold=hold, per_fold_3x=False)

    monkeypatch.setattr(insider_purchases, "evaluate_variant", spy_eval)
    monkeypatch.setattr(insider_purchases, "write_variant", spy_write)
    assert insider_purchases.main(args) == 0
    assert holds_eval == [h for _, h in holds_write]
    assert {h for h in holds_eval} == {21, 63} and len(holds_eval) == 10
