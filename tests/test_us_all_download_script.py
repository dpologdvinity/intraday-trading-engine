"""scripts/us_all_download.py: universe build and the resumable download end to end.

Everything runs on tiny synthetic caches and a fake Tiingo transport: no network, no keys.
"""

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ml import alphavantage, tiingo

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "us_all_download.py"
REAL_CLIENT = tiingo.TiingoClient


def _script():
    spec = importlib.util.spec_from_file_location("us_all_download", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _caches(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Synthetic sources: AAA active, BBB delisted, WAR a warrant (excluded by Massive type)."""
    root, massive_dir, av_dir = tmp_path / "root", tmp_path / "massive", tmp_path / "av"
    for folder in (root, massive_dir, av_dir):
        folder.mkdir()
    rows = [
        ("AAA", "NASDAQ", "Stock", "USD", "1995-01-03", "2026-12-31"),
        ("BBB", "NYSE", "Stock", "USD", "2005-01-03", "2016-01-04"),
        ("WAR", "NYSE", "Stock", "USD", "2015-01-05", "2026-12-31"),
    ]
    names = ["ticker", "exchange", "assetType", "priceCurrency", "startDate", "endDate"]
    table = pa.table({n: pa.array([r[i] for r in rows], pa.string()) for i, n in enumerate(names)})
    pq.write_table(table, root / "supported_tickers.parquet")
    records = {
        "tickers-active": [
            {
                "ticker": "AAA",
                "name": "Acme Inc",
                "active": True,
                "type": "CS",
                "primary_exchange": "XNAS",
            },
            {
                "ticker": "WAR",
                "name": "Acme Wts",
                "active": True,
                "type": "WARRANT",
                "primary_exchange": "XNYS",
            },
        ],
        "tickers-delisted": [
            {
                "ticker": "BBB",
                "name": "Beta Inc",
                "active": False,
                "type": "CS",
                "primary_exchange": "XNYS",
                "delisted_utc": "2016-01-04T05:00:00Z",
            }
        ],
    }
    for name, recs in records.items():
        (massive_dir / f"{name}.json").write_text(json.dumps({"results": recs}))
    header = ",".join(alphavantage.LISTING_COLUMNS)
    (av_dir / "listing-active-2012-12-31.csv").write_text(
        f"{header}\nAAA,Acme Inc,NASDAQ,Stock,1995-01-03,null,Active\nBBB,Beta Inc,NYSE,Stock,2005-01-03,null,Active\n"
    )
    (av_dir / "listing-delisted.csv").write_text(
        f"{header}\nBBB,Beta Inc,NYSE,Stock,2005-01-03,2016-01-04,Delisted\n"
    )
    return root, massive_dir, av_dir


def _price_body(count: int = 12) -> bytes:
    rows = [
        {
            "date": f"2012-03-{d:02d}T00:00:00.000Z",
            "close": 10.0,
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "volume": 100.0,
            "adjClose": 10.0,
            "adjOpen": 10.0,
            "adjHigh": 11.0,
            "adjLow": 9.0,
            "adjVolume": 100.0,
            "divCash": 0.0,
            "splitFactor": 1.0,
        }
        for d in range(1, count + 1)
    ]
    return json.dumps(rows).encode()


def _patched(monkeypatch, script, fail: set[str]):
    requested: list[str] = []

    def transport(url, headers):
        ticker = url.split("/tiingo/daily/")[1].split("/")[0]
        requested.append(ticker)
        if ticker in fail:
            raise tiingo.urllib.error.URLError("down")
        return _price_body()

    def make(token, rate_per_second):
        return REAL_CLIENT(token, rate_per_second, transport=transport, sleep=lambda s: None)

    monkeypatch.setattr(script.tiingo, "TiingoClient", make)
    monkeypatch.setenv("TIINGO_API_KEY", "SECRET-TOKEN-VALUE")
    return requested


def test_universe_then_download_end_to_end_and_resume(tmp_path, monkeypatch, capsys):
    script = _script()
    root, massive_dir, av_dir = _caches(tmp_path)
    paths = ["--root", str(root), "--massive-dir", str(massive_dir), "--av-dir", str(av_dir)]
    assert script.main(["universe", *paths]) == 0
    universe = json.loads((root / "universe.json").read_text())
    assert sorted(universe["symbols"]) == ["AAA", "BBB", "WAR"]
    assert not universe["symbols"]["WAR"]["in_panel"]
    requested = _patched(monkeypatch, script, fail=set())
    assert script.main(["download", "--root", str(root), "--cooldown", "0"]) == 0
    assert sorted(requested) == ["AAA", "BBB"]  # the warrant is never requested
    summary = json.loads((root / "summary.json").read_text())
    assert summary["stored"] == 2 and summary["not_yet_downloaded"] == 0
    assert summary["verify"]["problems"] == [] and (root / "audit.json").exists()
    assert "SECRET-TOKEN-VALUE" not in capsys.readouterr().out
    requested.clear()
    assert script.main(["download", "--root", str(root), "--cooldown", "0"]) == 0
    assert requested == []  # nothing left to request
    assert script.main(["verify", "--root", str(root)]) == 0


def test_a_failed_name_gives_a_nonzero_exit_and_a_resume_hint(tmp_path, monkeypatch, capsys):
    script = _script()
    root, massive_dir, av_dir = _caches(tmp_path)
    script.main(
        [
            "universe",
            "--root",
            str(root),
            "--massive-dir",
            str(massive_dir),
            "--av-dir",
            str(av_dir),
        ]
    )
    _patched(monkeypatch, script, fail={"BBB"})
    assert script.main(["download", "--root", str(root), "--cooldown", "0"]) == 1
    out = capsys.readouterr().out
    assert "resume with:" in out and "1 failed" in out


def test_download_without_a_universe_or_key_stops_with_a_message(tmp_path, monkeypatch):
    script = _script()
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="universe"):
        script.main(["download", "--root", str(tmp_path)])
    root, massive_dir, av_dir = _caches(tmp_path)
    script.main(
        [
            "universe",
            "--root",
            str(root),
            "--massive-dir",
            str(massive_dir),
            "--av-dir",
            str(av_dir),
        ]
    )
    with pytest.raises(SystemExit, match="TIINGO_API_KEY"):
        script.main(["download", "--root", str(root)])


def test_source_keys_are_required_before_any_request(tmp_path, monkeypatch):
    script = _script()
    for name in ("MASSIVE_API_KEY", "ALPHAVANTAGE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="MASSIVE_API_KEY"):
        script.main(["sources", "--only", "massive", "--massive-dir", str(tmp_path / "m")])
    with pytest.raises(SystemExit, match="ALPHAVANTAGE_API_KEY"):
        script.main(["sources", "--only", "alphavantage", "--av-dir", str(tmp_path / "a")])
