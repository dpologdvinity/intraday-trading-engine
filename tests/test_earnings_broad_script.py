"""Tests for scripts/earnings_broad.py (fake EDGAR transport, no network)."""

import importlib.util
import json
import sys
from datetime import UTC
from pathlib import Path

import numpy as np
import pytest
from test_earnings import FakeEdgar
from test_earnings_broad import SYMBOLS, _bars, _filings, _ns, _sessions

from hft.ideas.harness import PRIOR_TRIALS, SLIPPAGE_BPS
from hft.ideas.signals import Bars
from hft.ml.earnings import EdgarError, download_filings
from hft.ml.earnings_sue import SueEvent

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "earnings_broad.py"
spec = importlib.util.spec_from_file_location("earnings_broad", SCRIPT)
earnings_broad = importlib.util.module_from_spec(spec)
sys.modules["earnings_broad"] = earnings_broad
spec.loader.exec_module(earnings_broad)


def test_counts_cli_prints_years(tmp_path, capsys):
    download_filings(
        ["AAPL"],
        tmp_path,
        FakeEdgar(),
        file_name="edgar-8k-broad.parquet",
        with_reports=True,  # the 10-Q row must not be counted
    )
    capsys.readouterr()  # drop the download progress line
    code = earnings_broad.main(
        ["counts", "--earnings-root", str(tmp_path), "--name", "edgar-8k-broad"]
    )
    assert code == 0
    assert capsys.readouterr().out.splitlines() == ["2016 1", "2024 1", "names 1"]


def test_fetch_fails_when_more_than_a_quarter_is_skipped(tmp_path, monkeypatch, capsys):
    symbols = tmp_path / "s.txt"
    symbols.write_text("AAPL\nZZZZ\n")
    monkeypatch.setattr(earnings_broad, "EdgarClient", lambda agent: FakeEdgar())
    args = ["fetch", "--symbols-file", str(symbols), "--earnings-root", str(tmp_path / "e")]
    assert earnings_broad.main([*args, "--name", "x"]) == 1
    assert "1 skipped" in capsys.readouterr().out
    symbols.write_text("AAPL\n")
    assert earnings_broad.main([*args, "--name", "y"]) == 0


def test_fetch_passes_at_exactly_a_quarter_skipped(tmp_path, monkeypatch):
    symbols = tmp_path / "s.txt"
    symbols.write_text("AAPL\nAAPB\nAAPC\nZZZZ\n")  # 1 of 4 unmappable
    client = FakeEdgar()
    for name in ("AAPB", "AAPC"):
        key = "https://www.sec.gov/files/company_tickers.json"
        client.payloads[key][name] = {"cik_str": 320193, "ticker": name, "title": "x"}
    monkeypatch.setattr(earnings_broad, "EdgarClient", lambda agent: client)
    args = ["fetch", "--symbols-file", str(symbols), "--earnings-root", str(tmp_path / "e")]
    assert earnings_broad.main([*args, "--name", "q"]) == 0


# --- audit, reproduce, run, summarize ---------------------------------------------------

QUARTERS = (  # (quarter end, 8-K acceptance, 10-Q acceptance, z)
    ("2016-03-31", "2016-04-21T16:30:00", "2016-05-05T17:00:00", 2.5),
    ("2016-06-30", "2016-07-21T16:30:00", "2016-08-04T17:00:00", 1.5),
    ("2016-09-30", "2016-10-20T16:30:00", "2016-11-03T17:00:00", 0.5),
    ("2016-12-31", "2017-01-26T16:30:00", "2017-02-02T17:00:00", 3.0),
)


def _world():
    """Filings, SUE events and EPS values for every synthetic symbol."""
    rows, sue, eps = [], {}, {}
    for s_index, symbol in enumerate(SYMBOLS):
        sue[symbol] = []
        for q, (end, k_at, q_at, z) in enumerate(QUARTERS):
            acc = f"{symbol}-q{q}"
            rows.append((symbol, f"{symbol}-k{q}", "8-K", _ns(k_at)))
            rows.append((symbol, acc, "10-Q", _ns(q_at)))
            filed = _ns(q_at[:10] + "T00:00:00", UTC)
            sue[symbol].append(SueEvent(end, filed, acc, 0.1 * z, z))
            eps[(symbol, end, acc)] = 1.0 + 0.1 * q + 0.01 * s_index
    return _filings(rows), sue, eps


class FakeDocs:
    """EDGAR stand-in serving index.json listings and text documents."""

    def __init__(self, documents: dict[str, dict[str, str]], broken=()):
        self.documents, self.broken, self.calls = documents, set(broken), []

    def get(self, url):
        self.calls.append(url)
        folder = url.rsplit("/", 1)[0]
        acc = folder.rsplit("/", 1)[1]
        if acc in self.broken:
            raise EdgarError("EDGAR answered 404")
        names = self.documents[acc]
        return {"directory": {"item": [{"name": n} for n in [*names, "x-index.xml"]]}}

    def get_text(self, url):
        self.calls.append(url)
        parts = url.split("/")
        return self.documents[parts[-2]][parts[-1]]


def _patch_world(monkeypatch, tmp_path):
    filings, sue, eps = _world()
    sessions = _sessions()
    bars = _bars(sessions)
    seen = {}

    def fake_bars(root, symbols, split):
        seen["split"], seen["symbols"] = split, tuple(symbols)
        return bars

    monkeypatch.setattr(earnings_broad, "load_bars", fake_bars)
    monkeypatch.setattr(earnings_broad, "load_sessions", lambda root, b: sessions)
    monkeypatch.setattr(earnings_broad, "read_filings", lambda root, name: filings)
    monkeypatch.setattr(earnings_broad, "load_sue", lambda root, f, symbols: (sue, eps))
    monkeypatch.setattr(earnings_broad, "ml_stocks", lambda: list(SYMBOLS))
    symbols = tmp_path / "symbols.txt"
    symbols.write_text("\n".join(SYMBOLS) + "\n")
    return seen, symbols, filings, sue, eps


def _audit_docs(eps, missing: set[str]):
    """One main document and one exhibit per 8-K; accessions in `missing` omit the EPS."""
    docs = {}
    for q in range(4):
        acc = f"A-k{q}"
        value = eps[("A", QUARTERS[q][0], f"A-q{q}")]
        shown = "n/a" if acc in missing else f"{value:.2f}"
        docs[acc.replace("-", "")] = {  # EDGAR folders are the accession without dashes
            "main.htm": "<html><body><p>Results</p></body></html>",
            "ex99.htm": f"<td>Net income per share - <b>Diluted</b></td><td>$</td><td>{shown}</td>",
        }
    return docs


def _audit(monkeypatch, tmp_path, missing, broken=(), out=None):
    _, symbols, _, _, eps = _patch_world(monkeypatch, tmp_path)
    client = FakeDocs(_audit_docs(eps, missing), {b.replace("-", "") for b in broken})
    monkeypatch.setattr(earnings_broad, "EdgarClient", lambda agent: client)
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "test test@example.com")
    monkeypatch.setattr(earnings_broad, "DOCS_ROOT", tmp_path)
    symbols.write_text("A\n")
    out = out or tmp_path / "audit.json"
    code = earnings_broad.main(
        [
            "audit",
            "--earnings-root",
            str(tmp_path / "e"),
            "--symbols-file",
            str(symbols),
            "--sample",
            "4",
            "--docs-dir",
            str(tmp_path / "docs"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    return json.loads(out.read_text()), client


def test_audit_counts_and_verdict(monkeypatch, tmp_path):
    # A's quarter with z 0.5 is below the rule's lowest threshold, so 3 events qualify.
    report, client = _audit(monkeypatch, tmp_path, {"A-k0"})
    assert (report["matched"], report["unmatched"], report["unreadable"]) == (2, 1, 0)
    assert report["rule_b_entry"] == "8k"
    assert {r["status"] for r in report["events"]} == {"matched", "unmatched"}
    assert any((tmp_path / "docs" / "A-k0").iterdir())  # documents kept under the docs dir
    assert not any("x-index.xml" in c for c in client.calls)  # only .htm/.html/.txt fetched


def test_audit_creates_a_fresh_nested_output_folder(monkeypatch, tmp_path):
    out = tmp_path / "fresh" / "nested" / "audit.json"
    report, _ = _audit(monkeypatch, tmp_path, set(), out=out)
    assert out.exists() and report["rule_b_entry"] == "8k"


def test_audit_reuses_cached_documents_on_a_rerun(monkeypatch, tmp_path):
    _, first = _audit(monkeypatch, tmp_path, {"A-k0"})
    assert first.calls
    report, second = _audit(monkeypatch, tmp_path, {"A-k0"})
    assert second.calls == []  # index listings and documents all came from the docs dir
    assert report["unmatched"] == 1


def test_audit_two_unmatched_still_selects_the_8k_entry(monkeypatch, tmp_path):
    report, _ = _audit(monkeypatch, tmp_path, {"A-k0", "A-k1"})
    assert report["unmatched"] == 2 and report["rule_b_entry"] == "8k"


def test_audit_refuses_a_docs_dir_outside_tmp(monkeypatch, tmp_path):
    _, symbols, _, _, _ = _patch_world(monkeypatch, tmp_path)
    monkeypatch.setattr(earnings_broad, "DOCS_ROOT", tmp_path / "tmp")
    with pytest.raises(SystemExit, match="docs-dir"):
        earnings_broad.main(
            ["audit", "--symbols-file", str(symbols), "--docs-dir", str(tmp_path / "elsewhere")]
        )


def test_audit_three_unmatched_selects_the_10q_entry(monkeypatch, tmp_path):
    report, _ = _audit(monkeypatch, tmp_path, {"A-k0", "A-k1", "A-k3"})
    assert report["unmatched"] == 3 and report["rule_b_entry"] == "10q"


def test_audit_unreadable_is_counted_apart_from_unmatched(monkeypatch, tmp_path):
    report, _ = _audit(monkeypatch, tmp_path, set(), broken={"A-k1"})
    assert (report["matched"], report["unmatched"], report["unreadable"]) == (2, 0, 1)
    assert report["rule_b_entry"] == "8k"


def test_eps_near_diluted_handles_losses_and_distance():
    near = earnings_broad.eps_near_diluted
    assert near("Diluted loss per share (0.45)", -0.45)
    assert near("Diluted EPS -0.45", -0.45)
    assert near("diluted " + "x" * 400 + " 1.23", 1.23) is False  # beyond 300 characters
    assert near("Basic 1.23 and nothing else", 1.23) is False  # no 'diluted'
    assert near("Diluted 11.23", 1.23) is False  # not a substring of a longer number


def _known_edge_world(monkeypatch, tmp_path):
    """One A event whose trade nets a known excess; returns the expected mean excess in bp.

    All opens are 100 and all closes 100, except A closes 105 on day 0 (so its announcement
    return is the only positive one) and A opens 102 five sessions after its entry open.
    Hold 5: gross 2%, benchmark = 2% / 6 names, cost = two sides of (20 bp + slippage).
    """
    sessions = _sessions()
    shape = (len(sessions.dates), len(SYMBOLS))
    opens, closes = np.full(shape, 100.0), np.full(shape, 100.0)
    d0 = list(sessions.dates).index("2016-04-22")  # 16:30 acceptance: next session is day 0
    closes[d0, 0] = 105.0
    opens[d0 + 1 + 5, 0] = 102.0
    bars = Bars(sessions.dates, opens, opens, opens, closes, np.ones(shape), SYMBOLS, None)
    monkeypatch.setattr(earnings_broad, "load_bars", lambda root, symbols, split: bars)
    monkeypatch.setattr(earnings_broad, "load_sessions", lambda root, b: sessions)
    filings = _filings([("A", "k0", "8-K", _ns("2016-04-21T16:30:00"))])
    monkeypatch.setattr(earnings_broad, "read_filings", lambda root, name: filings)
    monkeypatch.setattr(earnings_broad, "ml_stocks", lambda: list(SYMBOLS))
    return (0.02 - 2 * (20 + SLIPPAGE_BPS) / 1e4 - 0.02 / 6) * 1e4


def _reproduce(tmp_path):
    return earnings_broad.main(
        [
            "reproduce",
            "--root",
            str(tmp_path),
            "--earnings-root",
            str(tmp_path / "e"),
            "--out",
            str(tmp_path / "reproduce"),
            "--half-spread-default",
            "20",
        ]
    )


def test_reproduce_prints_the_known_excess_and_label(monkeypatch, tmp_path, capsys):
    expected = _known_edge_world(monkeypatch, tmp_path)
    assert _reproduce(tmp_path) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"mean_excess_bp={expected:.1f} INVESTIGATE" in lines  # far from +14.9 bp
    assert abs(expected - earnings_broad.REPRODUCE_TARGET_BP) > 5


def test_reproduce_label_is_within_trigger_when_the_mean_is_near_the_target(
    monkeypatch, tmp_path, capsys
):
    expected = _known_edge_world(monkeypatch, tmp_path)
    monkeypatch.setattr(earnings_broad, "REPRODUCE_TARGET_BP", round(expected) + 4.0)
    assert _reproduce(tmp_path) == 0
    assert f"mean_excess_bp={expected:.1f} WITHIN_TRIGGER" in capsys.readouterr().out.splitlines()


def test_reproduce_writes_six_control_variants_on_the_ml_universe(monkeypatch, tmp_path):
    seen, _, *_ = _patch_world(monkeypatch, tmp_path)
    assert _reproduce(tmp_path) == 0 and seen["split"] == "development"
    configs = [
        json.loads(p.read_text()) for p in sorted((tmp_path / "reproduce").glob("*/config.json"))
    ]
    assert len(configs) == 6
    assert all(c["universe"] == "ml" and c["control"] is True for c in configs)
    assert {(c["threshold"], c["hold"]) for c in configs} == {
        (t, h) for t in (0.0, 0.02) for h in (5, 21, 42)
    }


def _run(monkeypatch, tmp_path, *extra):
    seen, symbols, *_ = _patch_world(monkeypatch, tmp_path)
    out = tmp_path / "out"
    code = earnings_broad.main(
        [
            "run",
            "--root",
            str(tmp_path),
            "--symbols-file",
            str(symbols),
            "--half-spread-default",
            "5",
            "--earnings-root",
            str(tmp_path / "e"),
            "--out",
            str(out),
            *extra,
        ]
    )
    return code, out, seen


def _configs(out):
    return [json.loads(p.read_text()) for p in sorted(out.glob("*/config.json"))]


def test_run_and_reproduce_create_their_output_folders(monkeypatch, tmp_path):
    _patch_world(monkeypatch, tmp_path)
    out = tmp_path / "new" / "deep" / "out"
    code = earnings_broad.main(
        [
            "run",
            "--root",
            str(tmp_path),
            "--symbols-file",
            str(tmp_path / "symbols.txt"),
            "--half-spread-default",
            "5",
            "--earnings-root",
            str(tmp_path / "e"),
            "--out",
            str(out),
            "--rule-b-entry",
            "8k",
            "--variants",
            "earnings-A-t0-h5",
        ]
    )
    assert code == 0 and (out / "counters.json").exists()


def test_run_refuses_rule_b_without_an_entry_or_audit(monkeypatch, tmp_path, capsys):
    code, out, _ = _run(monkeypatch, tmp_path)
    assert code != 0 and "audit" in capsys.readouterr().out
    assert not out.exists() or not _configs(out)  # nothing was scored


def test_run_writes_ten_variants_and_controls_on_synthetic_data(monkeypatch, tmp_path):
    code, out, seen = _run(monkeypatch, tmp_path, "--rule-b-entry", "8k")
    assert code == 0 and seen["split"] == "development"
    configs = _configs(out)
    scored = [c for c in configs if not c.get("control")]
    controls = [c for c in configs if c.get("control")]
    assert len(scored) == 10 and len(controls) == 2
    assert all(c["method"] == "earnings" and c["universe"] == "broad" for c in configs)
    rule_a = [c for c in scored if c["rule"] == "A"]
    rule_b = [c for c in scored if c["rule"] == "B"]
    assert {(c["threshold"], c["hold"]) for c in rule_a} == {
        (t, h) for t in (0.0, 0.02) for h in (5, 21, 42)
    }
    assert {(c["z_min"], c["hold"], c["entry"]) for c in rule_b} == {
        (z, h, "8k") for z in (1.0, 2.0) for h in (21, 42)
    }
    kinds = {(c["rule"], c.get("entry"), c["hold"]) for c in controls}
    assert ("control", "8k", 21) in kinds and ("B", "10q", 21) in kinds
    terciles = json.loads((out / "terciles.json").read_text())
    assert set(terciles) == {"announcement_return", "sue"}
    assert sum(terciles["announcement_return"]["counts"]) > 0
    assert sum(terciles["sue"]["counts"]) > 0
    counters = json.loads((out / "counters.json").read_text())
    assert counters["B-z1-8k"].get("no_8k_match", 0) == 0


def test_run_reads_the_entry_from_the_audit_and_flips_the_twin_control(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "audit.json").write_text(json.dumps({"rule_b_entry": "10q"}))
    code, out, _ = _run(monkeypatch, tmp_path)
    assert code == 0
    configs = _configs(out)
    assert {c["entry"] for c in configs if c.get("rule") == "B" and not c.get("control")} == {"10q"}
    twin = [c for c in configs if c.get("control") and c["rule"] == "B"]
    assert [c["entry"] for c in twin] == ["8k"]


def test_summarize_excludes_controls_from_trials(monkeypatch, tmp_path, capsys):
    code, out, _ = _run(monkeypatch, tmp_path, "--rule-b-entry", "8k")
    assert code == 0
    ledger = tmp_path / "ledger.md"
    ledger.write_text("")
    capsys.readouterr()
    code = earnings_broad.main(
        ["summarize", "--out", str(out), "--expected", "10", "--record", str(ledger)]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trials"] == PRIOR_TRIALS + 10 and len(summary["variants"]) == 10
    assert len(summary["controls"]) == 2 and summary["pbo_basis"] == "per_session"
    assert ledger.read_text().count("| earnings ") == 10  # controls never reach the ledger
    text = capsys.readouterr().out
    assert "Controls (not trials)" in text and "terciles" in text.lower()


def _write_calendar(root, sessions, close_shift=0):
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {"session_id": str(d), "open_ns": int(o), "close_ns": int(c) + close_shift}
        for d, o, c in zip(sessions.dates, sessions.open_ns, sessions.close_ns, strict=True)
    ]
    (root / "calendar.json").write_text(json.dumps(rows))


def test_run_calendar_root_defaults_to_data_ml():
    args = earnings_broad.build_parser().parse_args(["run", "--symbols-file", "s.txt"])
    assert args.calendar_root == Path("data/ml")


def test_resolve_sessions_accepts_identical_calendars_and_rejects_a_mismatch(tmp_path):
    sessions = _sessions(30)
    bars = _bars(sessions)
    _write_calendar(tmp_path / "ml", sessions)
    _write_calendar(tmp_path / "broad", sessions)
    resolved = earnings_broad.resolve_sessions(tmp_path / "ml", tmp_path / "broad", bars)
    assert list(resolved.dates) == list(sessions.dates)
    _write_calendar(tmp_path / "broad", sessions, close_shift=1)
    with pytest.raises(ValueError, match="calendar mismatch"):
        earnings_broad.resolve_sessions(tmp_path / "ml", tmp_path / "broad", bars)
    (tmp_path / "broad" / "calendar.json").unlink()  # no second calendar: nothing to compare
    earnings_broad.resolve_sessions(tmp_path / "ml", tmp_path / "broad", bars)


def test_run_records_the_calendar_root_in_counters(monkeypatch, tmp_path):
    code, out, _ = _run(
        monkeypatch, tmp_path, "--rule-b-entry", "8k", "--variants", "earnings-A-t0-h5"
    )
    assert code == 0
    assert json.loads((out / "counters.json").read_text())["calendar_root"] == "data/ml"
