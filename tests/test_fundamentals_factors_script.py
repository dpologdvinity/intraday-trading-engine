"""Tests for scripts/fundamentals_factors.py (synthetic tables and bars, no network)."""

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
from test_earnings_broad import _sessions

from hft.ideas.harness import PRIOR_TRIALS
from hft.ideas.signals import Bars
from hft.ml.fundamentals import FiscalYear

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fundamentals_factors.py"
spec = importlib.util.spec_from_file_location("fundamentals_factors", SCRIPT)
fundamentals_factors = importlib.util.module_from_spec(spec)
sys.modules["fundamentals_factors"] = fundamentals_factors
spec.loader.exec_module(fundamentals_factors)

NAMES = tuple(f"{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(30))


def _payload(years: int, with_10k: bool = True) -> dict:
    """A companyfacts document with `years` annual 10-K rows of Assets and Revenues."""
    assets, revenue = [], []
    for i in range(years if with_10k else 0):
        year = 2014 + i
        base = {"form": "10-K", "filed": f"{year + 1}-02-20", "accn": f"acc-{year}"}
        assets.append({**base, "end": f"{year}-12-31", "val": 100.0 + i})
        revenue.append({**base, "start": f"{year}-01-01", "end": f"{year}-12-31", "val": 50.0})
    units = {"units": {"USD": []}}
    gaap = {
        "Assets": {"units": {"USD": assets}},
        "Revenues": {"units": {"USD": revenue}},
        "GrossProfit": units,
    }
    return {"facts": {"us-gaap": gaap}}


def _write_facts(root: Path, payloads: dict[int, dict]) -> None:
    """Cache companyfacts files and a checksum manifest the way the downloader lays them out."""
    folder = root / "companyfacts"
    folder.mkdir(parents=True)
    digests = {}
    for cik, payload in payloads.items():
        data = gzip.compress(json.dumps(payload).encode())
        (folder / f"CIK{cik:010d}.json.gz").write_bytes(data)
        digests[f"CIK{cik:010d}.json.gz"] = hashlib.sha256(data).hexdigest()
    (root / "companyfacts.manifest.json").write_text(json.dumps({"sha256": digests}))


def _filings(ciks: dict[str, int]) -> pa.Table:
    return pa.table({"symbol": list(ciks), "cik": pa.array(list(ciks.values()), pa.int64())})


def test_extract_writes_tables_and_counts(monkeypatch, tmp_path, capsys):
    root = tmp_path / "e"
    _write_facts(root, {1: _payload(9), 2: _payload(2), 4: _payload(3, with_10k=False)})
    monkeypatch.setattr(
        fundamentals_factors,
        "read_filings",
        lambda r, n: _filings({"A": 1, "B": 2, "C": 3, "D": 4}),
    )
    symbols = tmp_path / "s.txt"
    symbols.write_text("A\nB\nC\nD\n")
    out = tmp_path / "out"
    args = ["extract", "--earnings-root", str(root), "--symbols-file", str(symbols)]
    assert fundamentals_factors.main([*args, "--out", str(out)]) == 0
    tables = json.loads((out / "fiscal-tables.json").read_text())
    assert sorted(tables) == ["A", "B", "D"] and len(tables["A"]) == 9 and tables["D"] == []
    row = tables["A"][0]
    assert {"end", "filed", "accession", "values", "prior_assets"} <= set(row)
    counts = json.loads((out / "extraction-counts.json").read_text())
    assert counts["names_with_min_years"]["assets"] == ["A"]
    assert counts["no_10k"] == ["D"] and counts["skipped_no_companyfacts"] == ["C"]
    text = capsys.readouterr().out
    assert "assets: 1 names" in text and "no 10-K: 1" in text


def _fiscal_tables(seed: int = 0) -> dict[str, list[FiscalYear]]:
    rng = np.random.default_rng(seed)
    tables = {}
    for name in NAMES[:-2]:  # the last two names have no table
        years = []
        for year in range(2013, 2018):
            revenue = float(rng.uniform(80, 120))
            values = {
                "revenue": revenue,
                "cogs": revenue * float(rng.uniform(0.4, 0.8)),
                "gross_profit": revenue * float(rng.uniform(0.2, 0.6)),
                "assets": float(rng.uniform(90, 110)),
                "net_income": float(rng.normal(8, 4)),
                "cfo": float(rng.normal(10, 4)),
            }
            years.append(
                FiscalYear(f"{year}-12-31", f"{year + 1}-02-20", f"a{year}", values, 100.0)
            )
        tables[name] = years
    return tables


def _bars(sessions) -> Bars:
    rng = np.random.default_rng(1)
    shape = (len(sessions.dates), len(NAMES))
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, shape), axis=0))
    opens = closes * (1 + rng.normal(0, 0.002, shape))
    return Bars(sessions.dates, opens, opens, opens, closes, np.ones(shape), NAMES, None)


def _setup_run(monkeypatch, tmp_path):
    sessions = _sessions(300)
    bars = _bars(sessions)
    seen = {}

    def fake_bars(root, symbols, split):
        seen["split"] = split
        return bars

    monkeypatch.setattr(fundamentals_factors, "load_bars", fake_bars)

    def fake_resolve(calendar_root, root, b):
        seen["resolve"] = (calendar_root, root, b)
        return sessions

    monkeypatch.setattr(fundamentals_factors, "resolve_sessions", fake_resolve)
    out = tmp_path / "out"
    out.mkdir()
    tables = {s: [y._asdict() for y in ys] for s, ys in _fiscal_tables().items()}
    (out / "fiscal-tables.json").write_text(json.dumps(tables))
    symbols = tmp_path / "s.txt"
    symbols.write_text("\n".join(NAMES) + "\n")
    args = ["run", "--root", str(tmp_path), "--symbols-file", str(symbols), "--out", str(out)]
    return args, out, seen


def _summaries(out):
    return [json.loads(p.read_text()) for p in sorted(out.glob("*/summary.json"))]


def test_run_writes_ten_variants_and_two_controls_on_synthetic_data(monkeypatch, tmp_path):
    args, out, seen = _setup_run(monkeypatch, tmp_path)
    assert fundamentals_factors.main(args) == 0
    assert seen["split"] == "development"
    assert seen["resolve"][0] == Path("data/ml") and seen["resolve"][1] == tmp_path
    assert seen["resolve"][2].symbols == NAMES
    configs = [json.loads(p.read_text()) for p in sorted(out.glob("*/config.json"))]
    assert len(configs) == 12
    controls = [c for c in configs if c.get("control")]
    assert {(c["factor"], c["hold"]) for c in controls} == {("momentum", 63), ("composite", 21)}
    plain = [c for c in configs if not c.get("control")]
    assert len(plain) == 10 and {c["hold"] for c in plain} == {63}
    assert all(c["method"] == "fundamentals" and c["top"] == 25 for c in configs)
    assert {c["factor"] for c in plain} == {"gp_a", "roa", "accruals", "asset_growth", "composite"}
    holds = {s["name"]: s["hold"] for s in _summaries(out)}
    assert holds["fund-control-composite-h21"] == 21 and holds["fund-gp_a-solo-h63"] == 63
    counters = json.loads((out / "counters.json").read_text())
    assert counters["skipped"] == list(NAMES[-2:]) and counters["calendar_root"] == "data/ml"
    assert counters["ranked"]["roa"]["2016"] == 28


def test_momentum_variant_picks_differ_from_the_solo_twin(monkeypatch, tmp_path):
    args, _, _ = _setup_run(monkeypatch, tmp_path)
    calls = []
    real = fundamentals_factors.top_picks

    def recording(score, top=25):
        calls.append(real(score, top))
        return calls[-1]

    monkeypatch.setattr(fundamentals_factors, "top_picks", recording)
    assert (
        fundamentals_factors.main([*args, "--variants", "fund-roa-solo-h63", "fund-roa-mom-h63"])
        == 0
    )
    solo, mom = calls
    assert solo.any() and mom.any() and not np.array_equal(solo, mom)


def test_run_refuses_a_missing_fiscal_table_file(monkeypatch, tmp_path, capsys):
    args, out, _ = _setup_run(monkeypatch, tmp_path)
    (out / "fiscal-tables.json").unlink()
    assert fundamentals_factors.main(args) == 2
    assert "extract" in capsys.readouterr().out


def test_run_rejects_unknown_variants(monkeypatch, tmp_path):
    args, _, _ = _setup_run(monkeypatch, tmp_path)
    assert fundamentals_factors.main([*args, "--variants", "nope"]) == 2


def test_summarize_excludes_controls_and_uses_hold_63_for_pbo(monkeypatch, tmp_path, capsys):
    args, out, _ = _setup_run(monkeypatch, tmp_path)
    assert fundamentals_factors.main(args) == 0
    ledger = tmp_path / "ledger.md"
    ledger.write_text("")
    code = fundamentals_factors.main(
        ["summarize", "--out", str(out), "--expected", "10", "--record", str(ledger)]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trials"] == PRIOR_TRIALS + 10 and len(summary["variants"]) == 10
    assert len(summary["controls"]) == 2 and summary["pbo_basis"] == "per_session"
    assert ledger.read_text().count("| fundamentals ") == 10
    assert "Controls (not trials)" in capsys.readouterr().out


def test_variant_plan_names():
    names = [n for n, _ in fundamentals_factors.variant_plan()]
    assert names[0] == "fund-gp_a-solo-h63" and "fund-composite-mom-h63" in names
    assert names[-2:] == ["fund-control-momentum-h63", "fund-control-composite-h21"]
    assert len(names) == 12
