"""scripts/index_timing.py: trial counting, ledger recording, control exclusion, quote paging.

Synthetic summaries and temporary ledgers only (pytest's tmp_path): the real
docs/research/idea-ledger.md is never read or written here.
"""

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.harness import ledger_trials
from hft.ml import index_timing as it
from hft.ml.wave2 import variant_id

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ti = _load("index_timing")


def _variant(rule: str, symbol: str, control: bool, excess: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = 400
    dates = np.datetime64("2019-01-02", "D") + np.arange(n).astype("timedelta64[D]")
    holding = rng.normal(3e-4, 1e-2, n)
    net = holding + excess + rng.normal(0.0, 1e-4, n)
    bh = it.Daily(holding, np.zeros(n), holding, 1)
    run = it.Daily(net, np.zeros(n), net, 2 * n)
    config = ti._config(rule, symbol, control)
    trips = {"entry": np.arange(n), "net": net}
    summary = it.score(rule, config, dates, run, run, bh, bh, trips, trials=400)
    summary["variant"] = variant_id(config)
    return summary


def _write_summary(out: Path, rules=it.RULES, pbo: float | None = 0.3) -> dict:
    variants = {}
    for k, rule in enumerate(rules):
        s = _variant(rule, "SPY", False, 2e-4 if k == 0 else -1e-4, k)
        variants[s["variant"]] = s
    controls = {}
    for k, (rule, symbol) in enumerate((("intraday-only", "SPY"), ("overnight-only", "QQQ"))):
        s = _variant(rule, symbol, True, 5e-4, 10 + k)  # controls that would "pass"
        controls[s["variant"]] = s
    result = {
        "method": "timing",
        "trials": 0,
        "expected": 5,
        "complete": len(variants) == 5,
        "pbo": pbo,
        "variants": variants,
        "controls": controls,
        "placebo": {},
        "post_decimal": {},
        "holding": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result))
    return result


def _ledger(path: Path, rows: int) -> Path:
    body = "".join(f"| 2026-12-0{1 + i % 9} | idea {i} | x |\n" for i in range(rows))
    path.write_text("# ledger\n\n| date | idea | signal |\n| --- | --- | --- |\n" + body)
    return path


def test_family_trials_counts_ledger_plus_expected_without_own_rows(tmp_path):
    ledger = _ledger(tmp_path / "ledger.md", 3)
    base = ledger_trials(ledger)
    assert ti.family_trials(ledger, ["aaaaaaaaaaaa"], 5) == base + 5
    with ledger.open("a") as handle:
        handle.write("| 2026-12-31 | timing aaaaaaaaaaaa overnight-only | sleeve |\n")
    assert ledger_trials(ledger) == base + 1
    assert ti.family_trials(ledger, ["aaaaaaaaaaaa"], 5) == base + 5  # not counted twice
    assert ti.family_trials(tmp_path / "missing.md", [], 5) == ledger_trials(tmp_path / "x") + 5


def test_record_is_idempotent_and_never_writes_controls(tmp_path, capsys):
    out = tmp_path / "artifacts"
    result = _write_summary(out)
    ledger = _ledger(tmp_path / "ledger.md", 4)
    trials = ledger_trials(ledger) + 5
    for _ in range(2):
        ti.summarize(out, expected=5, record=ledger, day=date(2026, 12, 31))
        rows = [x for x in ledger.read_text().splitlines() if "| timing " in x]
        assert len(rows) == 5
    text = ledger.read_text()
    for vid in result["variants"]:
        assert f"| timing {vid} " in text
    for vid in result["controls"]:
        assert vid not in text
    assert all(f"({trials} trials)" in row for row in rows)
    assert all("bp/day" in row for row in rows)
    saved = json.loads((out / "summary.json").read_text())
    assert saved["trials"] == trials and saved["complete"] is True
    assert not any(c["candidate"] for c in saved["controls"].values())
    assert "overnight-only" in capsys.readouterr().out


def test_incomplete_family_or_missing_pbo_has_no_candidate(tmp_path):
    out = tmp_path / "artifacts"
    _write_summary(out, rules=it.RULES[:4], pbo=0.1)
    ledger = _ledger(tmp_path / "ledger.md", 0)
    ti.summarize(out, expected=5, ledger=ledger)
    saved = json.loads((out / "summary.json").read_text())
    assert saved["complete"] is False
    assert not any(v["candidate"] for v in saved["variants"].values())
    _write_summary(out, pbo=None)
    ti.summarize(out, expected=5, ledger=ledger)
    saved = json.loads((out / "summary.json").read_text())
    assert not any(v["candidate"] for v in saved["variants"].values())
    assert not (tmp_path / "ledger.md").read_text().count("| timing ")  # no --record


class _FakeQuotes:
    """Pages of quotes keyed by page token; records each request's params."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, url, params):
        self.calls.append((url, dict(params)))
        return self.pages[params.get("page_token")]


def test_quote_pages_follow_tokens_and_stop_on_a_loop():
    from datetime import datetime

    start = datetime(2016, 2, 16, 9, 31, tzinfo=ti.NEW_YORK)
    end = datetime(2016, 2, 16, 9, 32, tzinfo=ti.NEW_YORK)
    client = _FakeQuotes(
        {
            None: {"quotes": [{"bp": 1.0, "ap": 1.01}], "next_page_token": "a"},
            "a": {"quotes": [{"bp": 2.0, "ap": 2.02}], "next_page_token": None},
        }
    )
    rows = ti._quotes(client, "SPY", start, end)
    assert len(rows) == 2 and client.calls[0][0].endswith("/v2/stocks/SPY/quotes")
    first = client.calls[0][1]
    assert first["start"] == "2016-02-16T14:31:00Z" and first["end"] == "2016-02-16T14:32:00Z"
    assert first["feed"] == "iex" and client.calls[1][1]["page_token"] == "a"
    looping = _FakeQuotes(
        {None: {"quotes": [], "next_page_token": "b"}, "b": {"next_page_token": "b"}}
    )
    from hft.history import HistoryError

    with pytest.raises(HistoryError):
        ti._quotes(looping, "SPY", start, end)


def test_spread_sample_sessions_and_half_spreads():
    cal = np.array(
        ["2016-02-12", "2016-02-16", "2016-05-16", "2016-08-15", "2016-11-30"], "datetime64[D]"
    )
    got = it.spread_sessions(cal, years=[2016])
    assert [d.isoformat() for d in got] == ["2016-02-16", "2016-05-16", "2016-08-15", "2016-11-30"]
    quotes = [
        {"bp": 200.00, "ap": 200.02},  # one cent each side of the mid: 0.5 bp
        {"bp": 0.0, "ap": 200.02},  # one-sided
        {"bp": 200.03, "ap": 200.02},  # crossed
        {"bp": 200.02, "ap": 200.02},  # locked
        {"bp": 100.00, "ap": 100.04},
    ]
    values, dropped = it.half_spreads_bps(quotes)
    assert dropped == 3
    assert values == pytest.approx([0.01 / 200.01 * 1e4, 0.02 / 100.02 * 1e4])


def test_verdict_applies_the_two_pre_run_tightenings():
    good = {"ci_low_bp": 0.4, "ci_high_bp": 2.0}
    weak = {"ci_low_bp": -0.3, "ci_high_bp": 2.0}
    below = {"ci_low_bp": -2.0, "ci_high_bp": -0.5}  # not "including" zero, still no support
    assert ti.verdict({"passed": False}, good, good) == "fail"
    assert ti.verdict({"passed": True}, weak, good) == "pass-on-early-data-only"
    assert ti.verdict({"passed": True}, below, good) == "pass-on-early-data-only"
    assert ti.verdict({"passed": True}, None, good) == "pass-on-early-data-only"
    assert ti.verdict({"passed": True}, good, weak) == "pass-on-suspect-opens"
    assert ti.verdict({"passed": True, "candidate": True}, good, good) == "candidate"
    assert ti.verdict({"passed": True, "candidate": False}, good, good) == "pass below the gate"


def test_masked_excess_and_sub_period():
    dates = np.array(["2001-12-31", "2002-01-02", "2002-01-03"] * 20, "datetime64[D]")
    e = np.tile([1e-4, 2e-4, 4e-4], 20)
    part = ti.sub_period(dates, e, 2002)
    assert part["from"] == 2002 and part["days"] == 40
    assert part["excess_bp"] == pytest.approx(3.0)
    keep = np.tile([True, True, False], 20)
    assert ti.masked_excess(e, keep)["excess_bp"] == pytest.approx(1.5)
