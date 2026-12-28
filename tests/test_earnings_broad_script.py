"""Tests for scripts/earnings_broad.py (fake EDGAR transport, no network)."""

import importlib.util
import sys
from pathlib import Path

from test_earnings import FakeEdgar

from hft.ml.earnings import download_filings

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
