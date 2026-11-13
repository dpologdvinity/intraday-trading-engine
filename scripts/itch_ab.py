"""Interleaved A/B comparison of two ITCH bench binaries (`hftcore_bench_itch`).

Runs `--pairs` pairs of processes pinned to one CPU of the track (0-3; CPUs 4-5 belong
to the paper bots). Half the pairs run A first and half B first, in an order shuffled
by `--seed`. Each process's full output is kept in `<out>/<label>/pairNN-<A|B>.log`;
the `RESULT` lines give one ns-per-message value per pass and process (the median of
the process's runs). For every pass found in both binaries' output the script prints
the paired statistics (ratio B/A, speedup 1 - B/A, wins, one-sided exact sign test),
then the gate on `--gate-metric`, the pass (a) regression check and, with `--aa`, the
A/A verdict that decides whether gates use 10 or 20 pairs.

    scripts/itch_ab.py --a cpp/build-base/hftcore_bench_itch --b cpp/build/hftcore_bench_itch \\
        --file day.itch --pairs 10 --seed 1 --cpu 2 --label attempt-1

`--bench-args` and `--args-b` take one shell-quoted string each (`--args-b "--flag"`
works: the value is taken even though it starts with `--`); `--env-b KEY=VALUE` sets an
environment variable for B only.

Output goes to stdout, `<out>/<label>/summary.txt` and `<out>/<label>/ab.json`. Exit
status: 0 when the comparison ran (whatever the gate says), 1 when a bench process
failed (its log is kept), 2 for bad arguments or an existing label directory.
"""

import argparse
import hashlib
import json
import os
import random
import shlex
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path

DEFAULT_BENCH_ARGS = "--in-ram --prefix-messages 50000000 --passes a,b --repeat 1"
DEFAULT_OUT = ".superpowers/sdd/2026-11-13-itch-book-speedup/results"
TRACK_CPUS = (0, 1, 2, 3)
SIGN_ALPHA = 0.011  # one-sided sign test level: 9 of 10 or 16 of 20 wins
CALIB_TOLERANCE = 0.05  # a pair's clock calibrations may differ by at most 5%
AA_BAND = 0.03  # A/A: the median ratio must stay within 1 +- 3%
REGRESSION_LIMIT = 1.03  # pass (a) may slow down by at most 3%
GLUED_OPTIONS = ("--bench-args", "--args-b")  # values that start with "--"

Value = int | float | str


def sign_p(n: int, wins: int) -> float:
    """Exact one-sided sign test: P(X >= wins) for X ~ Binomial(n, 1/2)."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def min_wins(n: int) -> int:
    """The smallest win count k with P(X >= k) <= SIGN_ALPHA (n + 1 if none)."""
    return next((k for k in range(n + 1) if sign_p(n, k) <= SIGN_ALPHA), n + 1)


def schedule(n: int, seed: int) -> list[str]:
    """Balanced run orders: n/2 pairs run A first ("AB"), n/2 B first, shuffled by seed."""
    orders = ["AB"] * (n // 2) + ["BA"] * (n // 2)
    random.Random(seed).shuffle(orders)
    return orders


def _number(text: str) -> Value:
    """int or float when the text is a number, else the text itself."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_results(text: str) -> dict[str, list[dict[str, Value]]]:
    """Fields of every `RESULT key=value ...` line, grouped by pass in output order."""
    runs: dict[str, list[dict[str, Value]]] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] != "RESULT":
            continue
        fields = {
            key: _number(value)
            for key, sep, value in (part.partition("=") for part in parts[1:])
            if sep
        }
        runs.setdefault(str(fields.get("pass")), []).append(fields)
    return runs


@dataclass(frozen=True)
class ProcessValue:
    """One process's value for one pass: medians over the pass's runs."""

    ns_per_msg: float
    calib_ns: float
    anon_huge_kib: int


def process_values(runs: dict[str, list[dict[str, Value]]]) -> dict[str, ProcessValue]:
    """Per pass with `ns_per_msg` in its RESULT lines: the medians of its runs."""
    values: dict[str, ProcessValue] = {}
    for name, rows in runs.items():
        timed = [row for row in rows if "ns_per_msg" in row]
        if not timed:
            continue
        values[name] = ProcessValue(
            ns_per_msg=statistics.median(float(row["ns_per_msg"]) for row in timed),
            calib_ns=statistics.median(float(row.get("calib_ns", 0.0)) for row in timed),
            anon_huge_kib=int(statistics.median(int(row.get("anon_huge_kib", 0)) for row in timed)),
        )
    return values


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


@dataclass(frozen=True)
class Summary:
    """Paired statistics of one metric over n pairs (B wins a pair when b < a)."""

    n: int
    a_median: float
    a_q1: float
    a_q3: float
    b_median: float
    b_q1: float
    b_q3: float
    median_ratio: float
    median_speedup: float
    speedup_q1: float
    speedup_q3: float
    wins: int
    wins_a: int
    sign_p: float
    min_wins: int


def summarize(a: list[float], b: list[float]) -> Summary:
    """Medians and inclusive quartiles of A, B and the speedups 1 - b/a; wins; sign test."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need at least two pairs of values")
    ratios = [y / x for x, y in zip(a, b, strict=True)]
    speedups = [1.0 - r for r in ratios]
    a_q1, a_median, a_q3 = _quartiles(a)
    b_q1, b_median, b_q3 = _quartiles(b)
    s_q1, s_median, s_q3 = _quartiles(speedups)
    wins = sum(y < x for x, y in zip(a, b, strict=True))
    n = len(a)
    return Summary(
        n=n,
        a_median=a_median,
        a_q1=a_q1,
        a_q3=a_q3,
        b_median=b_median,
        b_q1=b_q1,
        b_q3=b_q3,
        median_ratio=statistics.median(ratios),
        median_speedup=s_median,
        speedup_q1=s_q1,
        speedup_q3=s_q3,
        wins=wins,
        wins_a=sum(x < y for x, y in zip(a, b, strict=True)),
        sign_p=sign_p(n, wins),
        min_wins=min_wins(n),
    )


def calib_flag(a_calib: float, b_calib: float) -> bool:
    """True when the two processes of a pair ran at clearly different core clocks."""
    return abs(b_calib / a_calib - 1.0) > CALIB_TOLERANCE


@dataclass(frozen=True)
class AAVerdict:
    """A/A rule: two copies of one binary must look alike, else gates need 20 pairs."""

    median_ratio: float
    within: bool
    wins_b: int
    wins_a: int
    n: int
    sign_passes: bool
    verdict: str


def aa_verdict(median_ratio: float, wins_b: int, wins_a: int, n: int) -> AAVerdict:
    """gates_use_10 when the ratio stays within 1 +- 3% and neither copy wins the sign test."""
    within = 1.0 - AA_BAND <= median_ratio <= 1.0 + AA_BAND
    needed = min_wins(n)
    sign_passes = wins_b >= needed or wins_a >= needed
    verdict = "gates_use_10" if within and not sign_passes else "gates_use_20"
    return AAVerdict(median_ratio, within, wins_b, wins_a, n, sign_passes, verdict)


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def _env_pair(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interleaved A/B runs of two ITCH bench binaries with a paired sign test."
    )
    parser.add_argument("--a", type=Path, required=True, help="baseline bench binary")
    parser.add_argument("--b", type=Path, required=True, help="candidate bench binary")
    parser.add_argument("--file", type=Path, required=True, help="decompressed ITCH day")
    parser.add_argument("--pairs", type=int, required=True, help="even number of pairs, >= 2")
    parser.add_argument("--seed", type=int, required=True, help="seed of the order schedule")
    parser.add_argument("--cpu", type=int, required=True, help="one logical CPU, 0-3")
    parser.add_argument("--label", required=True, help="name of the new run directory")
    parser.add_argument("--bench-args", default=DEFAULT_BENCH_ARGS, help="arguments for A and B")
    parser.add_argument("--args-b", default="", help="extra arguments for B only")
    parser.add_argument(
        "--env-b",
        type=_env_pair,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="environment variable for B only (repeatable)",
    )
    parser.add_argument("--gate-metric", default="b", help="pass whose speedup is gated")
    parser.add_argument("--threshold", type=float, default=0.03, help="minimum median speedup")
    parser.add_argument("--aa", action="store_true", help="also apply the A/A rule")
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT), help="results directory")
    return parser


def _glue_values(argv: list[str]) -> list[str]:
    """Joins `--bench-args X` and `--args-b X` into `--opt=X`: their values start with
    `--`, which argparse would otherwise read as an option."""
    out: list[str] = []
    tokens = iter(argv)
    for token in tokens:
        if token in GLUED_OPTIONS:
            value = next(tokens, None)
            out.append(token if value is None else f"{token}={value}")
        else:
            out.append(token)
    return out


def _run(command: list[str], env: dict[str, str], log: Path) -> int:
    with log.open("wb") as handle:
        return subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, env=env, check=False
        ).returncode


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(_glue_values(sys.argv[1:] if argv is None else argv))
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be even and at least 2")
    if args.cpu not in TRACK_CPUS:
        parser.error("--cpu must be one of 0-3; CPUs 4-5 belong to the paper bots")
    if not args.label or args.label in {".", ".."} or "/" in args.label:
        parser.error("--label must be a plain directory name")
    run_dir: Path = args.out / args.label
    if run_dir.exists():
        parser.error(f"{run_dir} exists already; runs are never overwritten")
    for path in (args.a, args.b, args.file):
        if not path.is_file():
            parser.error(f"{path} is not a file")

    bench_args = shlex.split(args.bench_args)
    args_b = shlex.split(args.args_b)
    env_b = dict(args.env_b)
    env_text = ",".join(f"{k}={v}" for k, v in args.env_b)
    run_dir.mkdir(parents=True)

    orders = schedule(args.pairs, args.seed)
    values: list[dict[str, dict[str, ProcessValue]]] = []
    for index, order in enumerate(orders, start=1):
        pair: dict[str, dict[str, ProcessValue]] = {}
        for side in order:
            binary = args.a if side == "A" else args.b
            command = ["taskset", "-c", str(args.cpu), str(binary), str(args.file), *bench_args]
            env = dict(os.environ)
            if side == "B":
                command += args_b
                env.update(env_b)
            log = run_dir / f"pair{index:02d}-{side}.log"
            code = _run(command, env, log)
            if code != 0:
                print(f"itch_ab: {side} exited {code} in pair {index}; see {log}", file=sys.stderr)
                return 1
            pair[side] = process_values(parse_results(log.read_text(errors="replace")))
        values.append(pair)

    metrics = [
        m for m in sorted(values[0]["A"]) if all(m in p["A"] and m in p["B"] for p in values)
    ]
    if args.gate_metric not in metrics:
        print(f"itch_ab: no RESULT ns_per_msg for pass {args.gate_metric}", file=sys.stderr)
        return 1

    lines = [
        (
            f"AB label={args.label} pairs={args.pairs} seed={args.seed} cpu={args.cpu} "
            f"a={args.a} a_sha256={_sha12(args.a)} b={args.b} b_sha256={_sha12(args.b)} "
            f'bench_args="{args.bench_args}" args_b="{args.args_b}" env_b="{env_text}"'
        )
    ]
    record: dict[str, object] = {
        "label": args.label,
        "pairs": args.pairs,
        "seed": args.seed,
        "cpu": args.cpu,
        "a": str(args.a),
        "a_sha256": _sha12(args.a),
        "b": str(args.b),
        "b_sha256": _sha12(args.b),
        "bench_args": args.bench_args,
        "args_b": args.args_b,
        "env_b": env_b,
        "orders": orders,
    }
    # PAIR lines show each metric's own calib_ns, but a pair's calib_flag always compares
    # pass (b)'s calibrations (the gate pass), when pass (b) ran.
    calib_metric = "b" if "b" in metrics else None
    pair_rows: list[dict[str, object]] = []
    summaries: dict[str, Summary] = {}
    for metric in metrics:
        a = [p["A"][metric].ns_per_msg for p in values]
        b = [p["B"][metric].ns_per_msg for p in values]
        for index, (order, p) in enumerate(zip(orders, values, strict=True), start=1):
            va, vb = p["A"][metric], p["B"][metric]
            ca, cb = p["A"][calib_metric or metric], p["B"][calib_metric or metric]
            flagged = calib_flag(ca.calib_ns, cb.calib_ns)
            lines.append(
                f"PAIR {index:02d} order={order} metric={metric} a={va.ns_per_msg:.3f} "
                f"b={vb.ns_per_msg:.3f} ratio={vb.ns_per_msg / va.ns_per_msg:.5f} "
                f"speedup={1 - vb.ns_per_msg / va.ns_per_msg:.5f} a_calib={va.calib_ns:.4f} "
                f"b_calib={vb.calib_ns:.4f} calib_flag={int(flagged)} "
                f"a_huge_kib={va.anon_huge_kib} b_huge_kib={vb.anon_huge_kib}"
            )
            pair_rows.append(
                {
                    "pair": index,
                    "order": order,
                    "metric": metric,
                    "a": asdict(va),
                    "b": asdict(vb),
                    "calib_flag": flagged,
                }
            )
        s = summarize(a, b)
        summaries[metric] = s
        lines.append(
            f"SUMMARY metric={metric} a_median={s.a_median:.3f} a_q1={s.a_q1:.3f} "
            f"a_q3={s.a_q3:.3f} b_median={s.b_median:.3f} b_q1={s.b_q1:.3f} b_q3={s.b_q3:.3f} "
            f"median_ratio={s.median_ratio:.5f} median_speedup={s.median_speedup:.5f} "
            f"speedup_q1={s.speedup_q1:.5f} speedup_q3={s.speedup_q3:.5f} "
            f"wins={s.wins}/{s.n} sign_p={s.sign_p:.5f} min_wins={s.min_wins}"
        )
        lines.append(
            f"VALUES metric={metric} a={','.join(f'{x:.3f}' for x in a)} "
            f"b={','.join(f'{x:.3f}' for x in b)}"
        )

    gate = summaries[args.gate_metric]
    speedup_ok = gate.median_speedup >= args.threshold
    wins_ok = gate.wins >= gate.min_wins
    lines.append(
        f"GATE metric={args.gate_metric} threshold={args.threshold:.4f} "
        f"speedup_ok={_yes(speedup_ok)} wins_ok={_yes(wins_ok)} pass={_yes(speedup_ok and wins_ok)}"
    )
    record["gate"] = {
        "metric": args.gate_metric,
        "threshold": args.threshold,
        "speedup_ok": speedup_ok,
        "wins_ok": wins_ok,
        "pass": speedup_ok and wins_ok,
    }
    if "a" in summaries:
        ratio = summaries["a"].median_ratio
        ok = ratio <= REGRESSION_LIMIT
        lines.append(f"REGRESSION metric=a median_ratio={ratio:.5f} limit=1.03 ok={_yes(ok)}")
        record["regression"] = {"metric": "a", "median_ratio": ratio, "limit": 1.03, "ok": ok}
    if args.aa:
        aa = aa_verdict(gate.median_ratio, gate.wins, gate.wins_a, gate.n)
        lines.append(
            f"AA median_ratio={aa.median_ratio:.5f} within={_yes(aa.within)} "
            f"wins_b={aa.wins_b}/{aa.n} wins_a={aa.wins_a}/{aa.n} "
            f"sign_passes={_yes(aa.sign_passes)} verdict={aa.verdict}"
        )
        record["aa"] = asdict(aa)
    record["pair_values"] = pair_rows
    record["summaries"] = {metric: asdict(s) for metric, s in summaries.items()}

    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    (run_dir / "summary.txt").write_text(text)
    (run_dir / "ab.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
