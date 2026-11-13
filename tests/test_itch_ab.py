"""scripts/itch_ab.py: the interleaved A/B runner for ITCH bench binaries.

Covers the sign test, the order schedule, RESULT parsing, the summary statistics, the A/A
verdict, argument checks, and an end-to-end run with two fake bench executables (small
Python scripts printing RESULT lines). No real data and no hftcore are needed.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "itch_ab.py"


def _script():
    spec = importlib.util.spec_from_file_location("itch_ab", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ab():
    return _script()


def test_sign_test_values(ab):
    assert ab.sign_p(10, 9) == 11 / 1024
    assert ab.sign_p(20, 16) == 6196 / 2**20
    assert ab.min_wins(10) == 9
    assert ab.min_wins(20) == 16


def test_schedule_is_balanced_and_seeded(ab):
    for n in (2, 10, 20):
        orders = ab.schedule(n, 7)
        assert len(orders) == n
        assert orders.count("AB") == n // 2 and orders.count("BA") == n // 2
    assert ab.schedule(20, 11) == ab.schedule(20, 11)
    assert any(ab.schedule(20, s) != ab.schedule(20, s + 1) for s in range(5))


RESULT_TEXT = """file: 1.0 MiB mapped read-only
BENCH input=ram span_bytes=100 frames=10 prefix_messages=all passes=a,b,c repeat=3
  run  1  cpu-bound    0.001 s     20.0 ns/msg
RESULT pass=a run=1 messages=10 ns_per_msg=20.000 cpu_s=0.000000 wall_s=0.000001 major_faults=0 minor_faults=3 calib_ns=0.9000 anon_huge_kib=0 input=ram
RESULT pass=a run=2 messages=10 ns_per_msg=24.000 cpu_s=0.000000 wall_s=0.000001 major_faults=0 minor_faults=0 calib_ns=0.9100 anon_huge_kib=0 input=ram
RESULT pass=a run=3 messages=10 ns_per_msg=22.000 cpu_s=0.000000 wall_s=0.000001 major_faults=0 minor_faults=0 calib_ns=0.9200 anon_huge_kib=0 input=ram
RESULT pass=b run=1 messages=10 ns_per_msg=100.500 cpu_s=0.000001 wall_s=0.000002 major_faults=0 minor_faults=9 calib_ns=0.9300 anon_huge_kib=2048 input=ram
RESULT pass=c run=1 type=all n=10 mean_ns=90.0 p50_ns=80.0 p99_ns=200.0 p999_ns=300.0 max_ns=400.0 overhead_ns=10.0 calib_ns=0.9000 anon_huge_kib=0 input=ram
RESULTS are not this line
SELFCHECK c_matches_b=yes a_matches_b=yes d_matches_b=n/a validate=ok
"""


def test_parse_results(ab):
    runs = ab.parse_results(RESULT_TEXT)
    assert set(runs) == {"a", "b", "c"}
    assert [r["run"] for r in runs["a"]] == [1, 2, 3]
    first = runs["a"][0]
    assert first["messages"] == 10 and isinstance(first["messages"], int)
    assert first["ns_per_msg"] == 20.0 and isinstance(first["ns_per_msg"], float)
    assert first["input"] == "ram"
    assert runs["b"][0]["anon_huge_kib"] == 2048
    assert runs["c"][0]["type"] == "all"
    # Per-process values: the median of each pass's runs; pass c has no ns_per_msg.
    values = ab.process_values(runs)
    assert set(values) == {"a", "b"}
    assert values["a"].ns_per_msg == 22.0
    assert values["a"].calib_ns == pytest.approx(0.91)
    assert values["b"].ns_per_msg == 100.5
    assert values["b"].anon_huge_kib == 2048


def test_summary_statistics(ab):
    s = ab.summarize([10.0, 12.0, 14.0, 16.0], [9.0, 12.0, 13.0, 17.0])
    assert (s.a_q1, s.a_median, s.a_q3) == (11.5, 13.0, 14.5)
    assert (s.b_q1, s.b_median, s.b_q3) == (11.25, 12.5, 14.0)
    assert s.wins == 2 and s.wins_a == 1 and s.n == 4
    assert s.median_ratio == pytest.approx((13 / 14 + 1.0) / 2)
    assert s.median_speedup == pytest.approx((0.0 + (1 - 13 / 14)) / 2)
    assert s.speedup_q1 < s.median_speedup < s.speedup_q3
    assert s.sign_p == pytest.approx(ab.sign_p(4, 2))
    assert ab.calib_flag(1.0, 1.06) is True
    assert ab.calib_flag(1.0, 0.94) is True
    assert ab.calib_flag(1.0, 1.04) is False


def test_aa_verdict(ab):
    assert ab.aa_verdict(1.04, 5, 5, 10).verdict == "gates_use_20"
    assert ab.aa_verdict(1.00, 9, 1, 10).verdict == "gates_use_20"
    assert ab.aa_verdict(1.00, 1, 9, 10).verdict == "gates_use_20"
    calm = ab.aa_verdict(1.00, 5, 5, 10)
    assert calm.verdict == "gates_use_10" and calm.within and not calm.sign_passes


def _args(tmp_path: Path, a: Path, b: Path, *extra: str) -> list[str]:
    day = tmp_path / "day.bin"
    day.write_bytes(b"\x00\x00")
    return [
        "--a", str(a), "--b", str(b), "--file", str(day), "--pairs", "10", "--seed", "3",
        "--cpu", "0", "--label", "run1", "--out", str(tmp_path / "out"), *extra,
    ]  # fmt: skip


@pytest.mark.parametrize("cpu", ["4", "5", "7"])
def test_cpu_outside_the_track_exits_2(ab, tmp_path, cpu):
    args = _args(tmp_path, tmp_path / "a", tmp_path / "b")
    args[args.index("--cpu") + 1] = cpu
    with pytest.raises(SystemExit) as exc:
        ab.main(args)
    assert exc.value.code == 2


def test_odd_pairs_exit_2(ab, tmp_path):
    args = _args(tmp_path, tmp_path / "a", tmp_path / "b")
    args[args.index("--pairs") + 1] = "9"
    with pytest.raises(SystemExit) as exc:
        ab.main(args)
    assert exc.value.code == 2


def test_existing_label_exits_2(ab, tmp_path):
    (tmp_path / "out" / "run1").mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        ab.main(_args(tmp_path, tmp_path / "a", tmp_path / "b"))
    assert exc.value.code == 2


FAKE_BENCH = """#!{python}
import os, sys
print("fake bench", " ".join(sys.argv[1:]))
huge = int(os.environ.get("FAKE_HUGE", "0"))
for k, run_ns in enumerate([{a}, {a} + 1, {a} - 1], start=1):
    print(f"RESULT pass=a run={{k}} messages=50 ns_per_msg={{run_ns:.3f}} cpu_s=0.1 wall_s=0.2 "
          f"major_faults=0 minor_faults=0 calib_ns=0.9000 anon_huge_kib=0 input=ram")
print(f"RESULT pass=b run=1 messages=50 ns_per_msg={b:.3f} cpu_s=0.1 wall_s=0.2 "
      f"major_faults=0 minor_faults=0 calib_ns={calib:.4f} anon_huge_kib={{huge}} input=ram")
print("SELFCHECK c_matches_b=n/a a_matches_b=yes d_matches_b=n/a validate=n/a")
"""


def _fake(path: Path, a: float, b: float, calib: float) -> Path:
    path.write_text(FAKE_BENCH.format(python=sys.executable, a=a, b=b, calib=calib))
    path.chmod(0o755)
    return path


def test_end_to_end_with_fake_benches(ab, tmp_path, capsys):
    a = _fake(tmp_path / "bench_a", 20.0, 100.0, 0.9)
    b = _fake(tmp_path / "bench_b", 20.0, 90.0, 1.0)
    args = _args(tmp_path, a, b, "--env-b", "FAKE_HUGE=2048", "--args-b", "--opt-in")
    assert ab.main(args) == 0
    stdout = capsys.readouterr().out
    run_dir = tmp_path / "out" / "run1"
    logs = sorted(p.name for p in run_dir.glob("pair*.log"))
    assert logs == [f"pair{k:02d}-{x}.log" for k in range(1, 11) for x in "AB"]
    a_log = (run_dir / "pair01-A.log").read_text()
    b_log = (run_dir / "pair01-B.log").read_text()
    assert "--in-ram --prefix-messages 50000000 --passes a,b --repeat 1" in a_log
    assert "--opt-in" in b_log and "--opt-in" not in a_log
    summary = (run_dir / "summary.txt").read_text()
    assert summary == stdout
    lines = summary.splitlines()
    assert lines[0].startswith("AB label=run1 pairs=10 seed=3 cpu=0 ")
    assert 'env_b="FAKE_HUGE=2048"' in lines[0] and 'args_b="--opt-in"' in lines[0]
    pair_b = [line for line in lines if line.startswith("PAIR ") and " metric=b " in line]
    assert len(pair_b) == 10
    # --env-b reaches only B; calib differs by 11%, so every pair is flagged.
    assert all(" a_huge_kib=0 b_huge_kib=2048" in line for line in pair_b)
    assert all(" calib_flag=1 " in line for line in pair_b)
    assert any(
        line.startswith("SUMMARY metric=b ")
        and " median_ratio=0.90000 median_speedup=0.10000 " in line
        and " wins=10/10 " in line
        and " min_wins=9" in line
        for line in lines
    )
    assert "GATE metric=b threshold=0.0300 speedup_ok=yes wins_ok=yes pass=yes" in lines
    assert "REGRESSION metric=a median_ratio=1.00000 limit=1.03 ok=yes" in lines
    assert not any(line.startswith("AA ") for line in lines)
    assert any(line.startswith("VALUES metric=a a=20.000,") for line in lines)
    data = json.loads((run_dir / "ab.json").read_text())
    assert data["gate"]["pass"] is True
    assert data["pairs"] == 10 and len(data["pair_values"]) == 20  # metrics a and b
    assert data["summaries"]["b"]["wins"] == 10


def test_aa_line_and_failing_child(ab, tmp_path, capsys):
    a = _fake(tmp_path / "bench_a", 20.0, 100.0, 0.9)
    assert ab.main([*_args(tmp_path, a, a), "--aa"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "GATE metric=b threshold=0.0300 speedup_ok=no wins_ok=no pass=no" in lines
    assert any(
        line.startswith("AA median_ratio=1.00000 within=yes wins_b=0/10 wins_a=0/10 ")
        and line.endswith(" sign_passes=no verdict=gates_use_10")
        for line in lines
    )
    broken = tmp_path / "broken"
    broken.write_text(f"#!{sys.executable}\nimport sys\nprint('boom')\nsys.exit(3)\n")
    broken.chmod(0o755)
    args = _args(tmp_path, a, broken)
    args[args.index("--label") + 1] = "run2"
    assert ab.main(args) == 1
    assert any((tmp_path / "out" / "run2").glob("pair*.log"))
