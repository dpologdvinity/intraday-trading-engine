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


def _tables(tmp_path, drop_acceptance: int = 0):
    """Write events/trades parquet; returns the Form 4 filings table.

    One purchase per symbol per month in MONTHS (owners 100+i and 200+i, a few have sales
    only), 2013-2015 history in January so owners are classifiable and opportunistic.
    The first `drop_acceptance` purchase filings get no acceptance record.
    """
    root = tmp_path / "insider"
    root.mkdir(parents=True)
    events, trades, form4 = [], [], []
    for i, symbol in enumerate(SYMBOLS):
        cik = i + 1
        for year in (2013, 2014, 2015):
            trades.append((f"H-{symbol}-{year}", cik, 100 + i, "P", f"{year}-01-15"))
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
                trades.append((acc, cik, 100 + i, "P", f"{month}-08"))
            form4.append((symbol, acc, "4", _ns(f"{month}-10T12:00:00")))
    purchase_accs = [e["accession"] for e in events if e["has_purchase"]]
    dropped = set(purchase_accs[:drop_acceptance])
    form4 = [r for r in form4 if r[1] not in dropped]
    pq.write_table(pa.Table.from_pylist(events, schema=EVENT_SCHEMA), root / "events.parquet")
    names = ("accession", "issuer_cik", "owner_cik", "code", "trans_date")
    pq.write_table(
        pa.Table.from_pylist([dict(zip(names, t, strict=True)) for t in trades], TRADE_SCHEMA),
        root / "trades.parquet",
    )
    filings = _filings(form4)
    ciks = {s: i + 1 for i, s in enumerate(SYMBOLS)}
    rows = filings.to_pylist()
    for row in rows:
        row["cik"] = ciks[row["symbol"]]
    return root, pa.Table.from_pylist(rows, schema=filings.schema)


def _setup(monkeypatch, tmp_path, drop_acceptance: int = 0):
    root, filings = _tables(tmp_path, drop_acceptance)
    sessions = _sessions()
    bars = _bars(sessions)
    monkeypatch.setattr(insider_purchases, "load_bars", lambda r, s, split: bars)
    monkeypatch.setattr(insider_purchases, "resolve_sessions", lambda cal, r, b: sessions)
    monkeypatch.setattr(insider_purchases, "read_filings", lambda r, name: filings)
    symbols = root.parent / "symbols.txt"
    symbols.write_text("\n".join(SYMBOLS) + "\n")
    out = root.parent / "out"
    common = ["--symbols-file", str(symbols), "--insider-root", str(root)]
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
    assert counters["events"]["missing_acceptance"] == 0


def test_run_refuses_when_counts_say_stop(monkeypatch, tmp_path, capsys):
    common, out = _setup(monkeypatch, tmp_path, drop_acceptance=1)
    args = ["run", *common, "--out", str(out)]
    assert insider_purchases.main(args) == 2  # counts.json missing
    assert insider_purchases.main(["counts", *common, "--out", str(out)]) == 0
    assert insider_purchases.main(args) == 2  # verdict STOP
    assert "verdict" in capsys.readouterr().out
    assert not (out / "insider-A-h21").exists()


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
