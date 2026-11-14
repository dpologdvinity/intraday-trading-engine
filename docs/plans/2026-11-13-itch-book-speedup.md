# ITCH Order Book Speedup Implementation Plan

**Goal:** Find where the full-book time of the ITCH order book goes and reduce it with
changes that pass a pre-registered A/B gate, keeping the C++ book bit-identical to the
Python reference, then measure the result against the unchanged goal (parse plus full
book at or below 120 ns per message, mean, one core, the 2019-01-30 day) and publish
it whether the goal is met or missed.

**Spec:** [`docs/specs/2026-11-13-itch-book-speedup-design.md`](../specs/2026-11-13-itch-book-speedup-design.md)
(binding: the method, the A/A rule, the keep gate, the candidates, their thresholds
and triggers). Where this plan and the spec disagree, the spec wins and the plan is
amended.

**Tech stack:** C++20 (g++ 13.3 locally, GCC 15 in CI, clang 18), CMake + Ninja,
Catch2 v3.7.1, pybind11 2.13.6 via scikit-build-core; Python 3.12, pytest, ruff;
perf 6.8 (`cpu-clock:u` only), Valgrind 3.22 Cachegrind.

**Architecture.** Nothing outside the ITCH units changes behavior.

- Tooling first (Tasks 1-3): the bench `cpp/bench/bench_itch.cpp` gains in-RAM prefix
  runs, machine-readable `RESULT` lines, a per-run clock calibration (`calib_ns`), a
  layout-independent book digest, a memory-latency probe and Cachegrind markers;
  `scripts/itch_ab.py` runs interleaved A/B comparisons of two bench binaries and
  applies the gate statistics; a counters build (`HFTCORE_BOOK_STATS`) and an ablation
  pass (d) attribute the time.
- Task 4 profiles the unchanged book (measurement only) and fixes the candidate order
  in this file (a committed amendment) before any optimization is coded.
- Tasks 5-10 each try one candidate (or a small group, each item gated on its own) in
  `cpp/include/hftcore/{itch.hpp,order_book.hpp,itch_book.hpp}` and
  `cpp/src/{order_book.cpp,itch_book.cpp}`. Each attempt is committed, gated against
  the last kept state, and kept or reverted with its numbers in the attempt ledger.
- Task 11 measures the final state against the fixed baseline with the original
  full-day method; Task 12 documents it.

Tasks run in order on branch `perf/itch-book-speedup` in the worktree
`.worktrees/itch-speedup`. One subagent per task with a review after each.

## Global Constraints

Binding for every task.

- **Paths.** Work from the worktree root (`~/git/hft/.worktrees/itch-speedup`). The
  shared venv is `../../.venv`; the real day is `data/itch/01302019.NASDAQ_ITCH50`
  relative to the main checkout, so from the worktree:
  ```bash
  DAY=../../data/itch/01302019.NASDAQ_ITCH50
  RES=.superpowers/sdd/2026-11-13-itch-book-speedup/results   # git-ignored scratch
  ```
  Never write an absolute home path into any file, commit message or doc (use `~` or
  repo-relative paths).
- **CPUs.** Builds and tests: `taskset -c 0-3`, `-j 4`. Measurements: `taskset -c 2`, one
  process at a time, and nothing else from this track on CPUs 0-3 while a measurement
  runs (no builds, no tests). Logical CPUs 2 and 3 are SMT siblings of one core
  (`lscpu -e`: both core 1), so work on CPU 3 would share CPU 2's core. Never CPUs 4-5: the paper bots run there; never touch
  them (`pgrep -af "[h]ft trade"` only to note that they run).
- **Memory.** Every process below 8 GiB RSS. `--in-ram` is only used with prefixes of at
  most 4 GiB (the 50M gate prefix is about 1.5 GB, the 30M Cachegrind prefix less; the
  ctest uses a small synthetic file); the bench refuses `--in-ram` spans above 4 GiB. The final full-day
  replay must stay below 1 GiB.
- **Python.** Never install anything into the shared `.venv` (the paper bots use it).
  The module is built into the git-ignored `build/hftcore-py` and used via
  `PYTHONPATH` (entries on `PYTHONPATH` come before the venv's old `hftcore`):
  ```bash
  export PATH="$PWD/../../.venv/bin:$PATH"
  taskset -c 0-3 ../../.venv/bin/python -m pip install -q --no-deps --upgrade \
    --target build/hftcore-py ./cpp
  PYTHONPATH=build/hftcore-py HFT_REQUIRE_HFTCORE=1 taskset -c 0-3 \
    ../../.venv/bin/python -m pytest -q tests/test_itch.py tests/test_itch_parity.py \
    tests/test_itch_parity_script.py tests/test_itch_ab.py
  ../../.venv/bin/ruff check hft tests benchmarks scripts
  ../../.venv/bin/ruff format --check hft tests benchmarks scripts
  ```
  `--upgrade` is required: without it pip leaves an existing target directory alone.
  Check once per task that `PYTHONPATH=build/hftcore-py ../../.venv/bin/python -c
  "import hft, hftcore; print(hft.__file__, hftcore.__file__, hasattr(hftcore, 'ItchBook'))"`
  run from the worktree prints worktree paths and `True`. (`tests/test_itch_ab.py`
  exists from Task 1 on.)
- **Build directories** (all git-ignored; leave them for later tasks):

  | Directory | What | Configure |
  | --- | --- | --- |
  | `cpp/build` | Release, tests and benches: the B binary | `cmake -S cpp -B cpp/build -G Ninja -DHFTCORE_BUILD_TESTS=ON` |
  | `cpp/build-base` | Fixed baseline A binary, built once in Task 1 from a `git archive` snapshot of the Task 1 commit in `build/base-src`; never rebuilt or reconfigured | see Task 1 |
  | `cpp/build-prev` | A binary of a candidate's gate: snapshot of the commit the candidate starts from, in `build/prev-src` | see the gate procedure in Tasks 5-10 |
  | `cpp/build-asan` | Debug, ASan/UBSan, with benches (so `bench_itch_check` runs under ASan) | `-DCMAKE_BUILD_TYPE=Debug -DHFTCORE_SANITIZE=ON` |
  | `cpp/build-clang` | clang Release, tests and benches | `-DCMAKE_CXX_COMPILER=clang++` |
  | `cpp/build-stats` | Release with counters (Task 3 on) | `-DHFTCORE_BOOK_STATS=ON` |
  | `cpp/build-fp` | Release plus `-g -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer` for perf and Cachegrind (Task 4) | `-DCMAKE_CXX_FLAGS=...` |
  | `cpp/build-lto-v3` | LTO for x86-64-v3, only for the `-ffp-contract=off` check (Task 10); never measured or shipped | see Task 10 |
  | `build/hftcore-py` | Python module target directory | pip `--target` |

- **Build and test commands** (every code task runs all of them before it is done):
  ```bash
  export PATH="$PWD/../../.venv/bin:$PATH"
  taskset -c 0-3 cmake -S cpp -B cpp/build -G Ninja -DHFTCORE_BUILD_TESTS=ON
  taskset -c 0-3 cmake --build cpp/build -j 4
  taskset -c 0-3 ctest --test-dir cpp/build --output-on-failure
  taskset -c 0-3 cmake -S cpp -B cpp/build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DHFTCORE_SANITIZE=ON
  taskset -c 0-3 cmake --build cpp/build-asan -j 4
  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    taskset -c 0-3 ctest --test-dir cpp/build-asan --output-on-failure
  taskset -c 0-3 cmake -S cpp -B cpp/build-clang -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DHFTCORE_BUILD_TESTS=ON
  taskset -c 0-3 cmake --build cpp/build-clang -j 4 && taskset -c 0-3 ctest --test-dir cpp/build-clang
  # GCC 15 (the CI compiler); the image has no cmake/ninja; the source is mounted read-only
  docker run --rm --cpuset-cpus=0-3 -v "$PWD":/src:ro -w /src gcc:15 sh -c '
    apt-get update -qq && apt-get install -y -qq cmake ninja-build >/dev/null &&
    cmake -S cpp -B /tmp/b -G Ninja -DHFTCORE_BUILD_TESTS=ON &&
    cmake --build /tmp/b -j 4 && ctest --test-dir /tmp/b --output-on-failure'
  ```
  From Task 3 on, also build and test `cpp/build-stats` (`-DHFTCORE_BOOK_STATS=ON`) and
  run the GCC 15 container once more with `-DHFTCORE_BOOK_STATS=ON`.
- **Warnings.** All targets compile warning-free with `-Wall -Wextra -Wpedantic -Werror`
  on GCC 13, GCC 15 and clang. Fix warnings at the root; no pragmas, no `-Wno-*`.
- **Digests.** After every task that changes code, the 50M-prefix digest equals the
  baseline (Task 1 records it):
  ```bash
  taskset -c 0-3 cpp/build/hftcore_bench_itch "$DAY" --in-ram --prefix-messages 50000000 --passes none --digest
  ```
  Every candidate attempt and Task 11 also check the full-day digest
  (`--passes none --digest` without `--in-ram`; it walks the mapping in released 256 MiB
  windows, so its RSS stays below 1 GiB). The digest code in the bench is frozen
  after Task 1.
- **Parity.** The C++ book stays bit-identical to `hft/itch.py`; a difference is a bug.
- **Data.** Raw ITCH data, per-order output, perf data and Cachegrind output never go
  into git. Docs and commits carry only counters, hashes and timings.
- **Commits.** Conventional Commits (`feat(cpp): ...`, `test(cpp): ...`, `perf(cpp): ...`,
  `docs(plan): ...`), small and scoped, specific files staged after `git status`, no
  `Co-Authored-By` trailers. The lefthook pre-commit hook (gitleaks, ruff, typos) must
  pass; fix what it reports instead of skipping it.
- **Files.** Every new file starts with a comment or docstring saying what it is for.
  Delete temporary files you create (keep build directories and `$RES`).

## Execution order (fixed by Task 4)

Fixed by Task 4 on 2026-11-13, from the profile in "Measurement record" (provisional
order was Task 5, 6, 7, 8, 9, 10; corrected the same day in review fix round 1, which
added the delete path to the 9a bound). Task headings keep their numbers.

**Final order: Task 5, 6, 7, 8, 9, 10** (the provisional order). Estimates are the ns per message each
candidate can remove from the 50M-prefix pass (b) median of the baseline (187.4 ns,
`t4-ablation`), each judged alone (the candidates overlap: prefetch also hides part of
what the locality hash and huge pages target, so later gates may find less). Perf
shares are of the timed samples (97.7% of all; the rest is the untimed frame walk and
`calib_ns`).

| Position | Task | Candidate | Estimate | Basis |
| --- | --- | --- | --- | --- |
| 1 | 5 | Lookahead prefetch | about 60 ns (47-71), 32% | Waits the hooks target: the map-slot load in `OrderMap::find` 37.1% of timed samples (69.5 ns), the pool-entry load in `remove` 10.6% (19.9 ns), the side-vector header load in `lower` 2.5% (4.7 ns): 94 ns at most. Cachegrind LL read misses the hooks reach (find 0.743 + `remove` 0.126 = 0.87 per message; the 0.193 in `OrderMap::erase` are left out, as they are plausibly the next slot line read by the backward-shift scan, which a home-slot prefetch does not reach; low confidence, Cachegrind models no hardware prefetcher) times the probe latency at 32-128 MiB with 4 KiB pages (125-165 ns) gives 109-143 ns if they were serial, so roughly 13-34% already overlaps; expect half to three quarters of the 94 ns hidden. Not reachable by the hooks: the level binary search (its address needs the search) and the FIFO neighbors' pool entries. |
| 2 | 6 | Stable level handles | about 26 ns, 14% | `lower` called on the erase and partial-reduce side (`remove`, `reduce`, half of `replace`): 16.0% of timed samples (29.9 ns); the counters give erase plus reduce as 50.1% of all level searches (50M), median side size [32, 64) levels, p90 [256, 512). Minus one level-node access per erase or reduce (about 3-7 ns), plus about 1.8 ns from memmoves of 8-B index entries (3/4 of the memmove time, which is 1.25% of timed samples or 2.3 ns). Not counted: searching the index from the back may also shorten the insert-side search (`lower` under `add` 5.2% of timed samples, 9.8 ns; median insert position [2, 4) levels from the back). |
| 3 | 7 | Locality-preserving map hash | about 25 ns, 13% (uncertain) | The add's duplicate-check slot miss (`find` under `add`, 92.9% of it on the slot load): 20.8% of timed samples (38.9 ns), plus the replace's new-ref lookup (about half of `find` under `replace`, 2.7%, 5 ns): 44 ns at most. About 0.58 inserted refs per ref value (191,919,099 inserts, refs up to at least 329,176,402), so about 2.3 inserts land on each 64-B line of 4 slots and 55-80% of these misses would become hits; longer probe runs from clustering are not measured. Within the uncertainty of Task 6's estimate: a tie, so the provisional order stays. |
| 4 | 8 | Huge pages | about 14 ns, 7.5% | Measured: the zero-code tunable A/B gave a median speedup of 7.48% (13.7 ns), 10 of 10 wins. Trigger (>= 3%) fired. |
| 5 | 9 | 9a single-probe map API, then 9b hot per-locate header (9c see below) | 9a about 5 ns (2.7%; at most 6.6-8.2 ns, 3.5-4.4%); 9b about 3 ns (at most 5.7 ns, 3.06%) | 9a: the add's insert probe (`OrderMap::insert` inclusive without `grow`, 0.95% of timed samples) and the probe of every `OrderMap::erase` the design replaces with `erase_at` (inclusive 2.57%: under `remove` 2.07, `replace` 0.40, `reduce` 0.10): at most 3.52% (6.6 ns); 4.35% (8.2 ns) when the out-of-line `OrderMap::home` samples that frame-pointer unwinding attributes to `insert_order` (0.25%) and `erase_order` (0.58%) are counted as `insert`'s and `erase`'s own hashes. Point estimate: the annotation puts 54% of `erase`'s samples in its prologue, hash call and probe walk (24% in the backward-shift scan and 22% in the slot clear and epilogue, which stay), so about 1.4% plus half of its hash samples (0.3%; the shift scan also hashes) plus about 1.0% of the insert's probe and hash (its slot write stays): 2.7%. The second probe hits the line the first one loaded, so only instructions go. The bound is not below 3%, so 9a is attempted. 9b: `crossed` plus `check_crossed` self time 3.06% of timed samples; Cachegrind 0.28 D1 read misses per message in `crossed`; the bound is not below 3%, so it is attempted. Task 9 (about 8 ns for 9a and 9b) before Task 10 (about 5 ns); per candidate 9a and LTO tie at about 5 ns, so the provisional order stays either way. |
| 6 | 10 | LTO (10a), then the candidate 9 trigger | about 5 ns (at most 9 ns), 2-5% | Self time of the out-of-line wrappers and the hash: 4.8% of timed samples (handlers, `add`, `reduce`, `tally`, `print`, `check_crossed`, `OrderMap::home` 1.4%). The Release `order_book.cpp.o` calls `OrderMap::find`, `OrderMap::home`, `lower`, `erase_order` and `insert_order` out of line even within the file (the library is compiled `-fPIC`, and GCC keeps exported functions interposable), so the gain needs LTO's link-time resolution. Candidate 9's trigger is evaluated at the start of Task 10 as pre-registered; its ref-age input does not depend on the code and is 44.6% on the full day (the trigger needs 80%). |

Not attempted, with a measured bound below the 3% keep threshold (Task 9 adds its
ledger row). The bound is fixed in ns, so it grows as a share when kept candidates make
pass (b) faster: when Task 9 reaches 9c (after 9a and 9b), 9c is attempted after all if
the last kept state's 50M pass (b) median is below 123 ns, where its bound reaches 3%.

- **9c opt-in presizing:** at most 3.7 ns (2.0%). User side 0.8 ns: `OrderMap::grow`
  0.21% inclusive (6 grows, 2,064,384 slots rehashed), vector reallocation and malloc
  frames 0.19%, the pool copies (22 reallocations, 67,108,832 B) about 1% of the
  memmove bytes. Kernel side at most 2.9 ns: the book's kernel time is 0.21 s per
  50M-message process (median of 5 pairs of `--passes a` and `--passes b` under
  `/usr/bin/time`; pairwise -0.24 to +0.41 s, and it includes the untimed teardown),
  4.2 ns per message, and presizing can move at most 69% of the book's 70,144
  timed-span faults out of the timed span (about 32,300 map-growth and 16,400
  pool-reallocation pages). The largest single pair (0.41 s) would give 6.5 ns (3.4%);
  as everywhere in this method the median decides, and the re-check above covers the
  margin.
- **Candidate 9** is not decided here (see position 6).

Gate pair count: **`N_GATE` = 10** (A/A `gates_use_10`). Minimum wins: 9 of 10.

Seeds used by Task 4: 1 (`t4-aa`), 2 (`t4-thp-tunable`), 3 (`t4-ablation`). The next
seed is 4.

Seeds used by Task 5: 4 (`t5-tune-8-3`), 5 (`t5-tune-16-6`), 6 (`t5-tune-32-12`), 7
(`t5-gate`), 8 (`t5-gate-parse`). The next seed is 9.

Seeds used by Task 6: 9 (`t6-gate`; no tuning runs). The next seed is 10.

## Measurement record

Filled in by Tasks 1, 4 and 11 (hashes, counters and timings only).

- Baseline digests (Task 1): base commit `4158c6e38d75b0f487f0d5fad10ef956e5ae740e`
  (`git archive` snapshot of `cpp/` built once in `cpp/build-base`), `hftcore_bench_itch`
  SHA-256 `3fcb627ce4fea7f0e3c85f370e05ecf8f5c00b581e26f7d85375d6647067dace`.
  - 50M prefix, in RAM:
    `DIGEST frames=50000000 checkpoints=5 every=10000000 fnv1a64=aded838d21e4a24d`
    (`cpp/build` at the same commit gives the same line).
  - Full day, mmap:
    `DIGEST frames=368366634 checkpoints=37 every=10000000 fnv1a64=d8f7171558e11bfb`
    (maximum RSS 424 MiB by `/usr/bin/time -v`, below the 1 GiB limit).
- A/A result and `N_GATE` (Task 4, 2026-11-13; `taskset -c 2`, 50M prefix in RAM,
  `--passes a,b --repeat 1`; environment in `$RES/t4-env.txt`): `t4-aa`, seed 1,
  `cpp/build-base` against itself, 10 pairs:
  `AA median_ratio=1.02712 within=yes wins_b=2/10 wins_a=8/10 sign_passes=no verdict=gates_use_10`,
  so **`N_GATE` = 10**. Pass (b) medians A 182.0, B 186.5 ns/msg; speedup IQR -3.6% to
  -0.6% (the identical copy labeled B ran slower in 8 pairs; P(X >= 8 | 10) = 0.055, not
  significant). Pass (a) of the same identical binaries: median ratio 1.136
  (`REGRESSION ... ok=no`), so pass (a) (about 0.5 s per run) varies between identical
  binaries by more than the 3% parser limit. `calib_ns` ranged 0.85-2.06 and flagged 8
  of 10 pairs; pass (b) did not follow it. Gate condition 4 was amended on 2026-11-13
  from this data, before any candidate was coded (spec; gate procedure step 6).
- Huge-page tunable (Task 4): `t4-thp-tunable`, seed 2, 10 pairs, `cpp/build-base`
  against itself with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` for B: median speedup
  **7.48%** (IQR 5.97% to 10.02%), wins 10/10, sign p 0.00098; pass (b) medians A 183.5,
  B 169.7 ns/msg. B's `anon_huge_kib` 67,584-155,648 in every pair (A: 0), so the tunable
  took effect; B's timed-span minor faults 6,607-39,209 (8 pairs below 8,400) against
  A's 70,144, so part of the gain is fewer faults and part fewer page walks. Task 8's
  trigger (>= 3%) fired.
- Attribution (Task 4). Ablation `t4-ablation`, seed 3, `cpp/build` against itself
  with `--passes a,b,d`, medians of all 20 processes (every `d_matches_b=yes`). Perf:
  `cpu-clock:u` at 4 kHz on `cpp/build-fp` (same out-of-line calls in
  `order_book.cpp.o` as the Release build), one 50M in-RAM pass (b) run (47,260
  samples; that run measured 235.8 ns/msg). The brief's `--call-graph fp` was refused at
  `perf_event_paranoid` 2 because it also asks for kernel call chains; the run used
  `--call-graph fp --user-callchains`. Cachegrind: messages 20M-30M (I1 32 KiB 8-way,
  D1 48 KiB 12-way, LL 12 MiB 12-way); it models no L2, no TLB and no hardware
  prefetcher, so the input stream's misses (in `dispatch`) are counted although the
  prefetcher hides them. Counters: `cpp/build-stats`, pass (b) on the full day (mmap) and
  on the 50M prefix. Timings come only from the default builds.

  | Component | Measure | ns/msg or % | Source |
  | --- | --- | --- | --- |
  | Parse | median (a) | 11.1 ns (5.9%) | `t4-ablation` |
  | Order map + pool | median (d) - median (a); slightly understated, (a) also checksums every field | 62.8 ns (33.5%) | `t4-ablation` |
  | Levels + FIFO links + feed handler | median (b) - median (d) | 113.5 ns (60.5%) | `t4-ablation` |
  | Total | median (b) (IQR 184.3-190.0) | 187.4 ns | `t4-ablation` |
  | `OrderMap::find` | self share (callers: `add` 21.9, `remove` 10.8, `replace` 5.2, `reduce` 0.9); 92.9% of its samples on the slot load | 39.0% | perf |
  | `OrderBook::lower` (level binary search) | self (`remove` 13.2, `add` 5.1, `replace` 3.1, `reduce` 0.9); 73% just after the level-price compares (misses and mispredictions not separable without hardware counters), 11% on the side-vector header load | 22.2% | perf |
  | `OrderBook::remove` | self; 88.5% on the first load of the order's pool entry | 11.7% | perf |
  | Other symbols | `erase_order` 3.6, `insert_order` 3.4, `crossed` 2.8, `dispatch` 2.5, `OrderMap::erase` 2.5, `OrderMap::home` 1.4 (out of line), `replace` 1.4, memmove 1.2, `main` 1.1, `OrderMap::insert` 0.9, untimed frame walk and `calib_ns` 2.3 | % of samples | perf |
  | By message handler | Delete 42.3, Add 32.9, Replace 12.2, dispatch outside handlers 5.9, Executed 1.6, Cancel 1.3 | % of samples | perf |
  | Cachegrind, all | per message: 556.5 instructions; D1 read misses 6.82, write 0.57; LL read misses 1.876, write 0.131 | per message | Cachegrind |
  | Cachegrind, LL read misses by function | `find` 0.743, `dispatch` 0.427 (input stream), `lower` 0.210, `OrderMap::erase` 0.193, `remove` 0.126, memcpy 0.068; LL write misses `erase_order` 0.073, `insert_order` 0.057 | per message | Cachegrind |
  | Cachegrind, D1 read misses and instructions | D1 read misses: `lower` 2.67, `find` 1.16, memcpy 0.89, `remove` 0.50, `dispatch` 0.43, `crossed` 0.28; instructions: `lower` 94.6, `dispatch` 81.1, `insert_order` 50.5, `OrderMap::home` 49.1, `find` 40.3, `OrderMap::erase` 38.1 | per message | Cachegrind |
  | Level-search size (levels on the side) | median bucket / p90 bucket / mean, full day: insert [32, 64) / [256, 512) / 158.8; erase [32, 64) / [256, 512) / 159.4; partial reduce [32, 64) / [128, 256) / 119.2. 50M: insert and erase the same buckets (means 153.5, 153.0); reduce [8, 16) / [64, 128) / 62.5 | levels | counters |
  | Level memmove | bytes per message: 109.0 full day, 136.4 on 50M (per level insert or erase: mean 340 B, median bucket [64, 128), p90 [512, 1024)) | B/msg | counters |
  | Map probes | mean slots per find / insert / erase: 1.81 / 1.83 / 1.80 full day, 1.70 / 1.72 / 1.69 on 50M; backward shift 0.02 entries per erase | probes | counters |
  | Ref age of successful lookups | share below 2^22: 44.6% full day (73.8% below 2^23); 79.5% on 50M | % | counters |
  | Free-list reuse | share of inserts that reuse a freed pool entry: 99.1% full day (median reuse age [1, 2) operations), 93.9% on 50M | % | counters |
  | Growth | map grows 6 (2,064,384 slots rehashed); pool appends 1,742,866 (50M: 1,594,570), reallocations 22, 67,108,832 B copied; the same grows and reallocations on 50M | counts | counters |
  | Book kernel time (extra, not in the brief) | sys time of `--passes b` minus `--passes a`, 5 pairs, 50M in RAM: median 0.21 s (pairwise -0.24 to 0.41 s, includes the untimed teardown) for about 72,600 extra faults | 4.2 ns/msg | `/usr/bin/time` |
  | Memory probe, 4 KiB pages | ns per dependent load: 8 MiB 105.5, 32 MiB 125.3, 512 MiB 281.7 | ns | `--mem-probe` |
  | Memory probe, 2 MiB pages | 8 MiB 111.2, 32 MiB 115.8, 512 MiB 227.0 (only 202,752 KiB of the 512 MiB buffer was huge-page backed; 128 MiB likewise partial) | ns | `--mem-probe` |

  Session drift: pass (b) on the same prefix measured 159-214 ns/msg (medians 182-188)
  in the three A/B runs (19:24-19:38) and 228-269 ns/msg in the default-build runs
  from 19:43 on (guest idle, `calib_ns` unchanged); only interleaved pairs compare.
- Final measurement (Task 11): _pending_

## Attempt ledger

One row per attempt or tuning run, added by the task that ran it. Candidates not
attempted get a row saying so and why. From the 2026-11-13 amendment on, the "Pass (a)
ratio" column records condition 4: "identical" (disassembly check), or the dedicated
pass (a) A/B's median ratio with A's wins and its label and seed; "n/a" when
`itch.hpp` did not change.

| ID | Task | Candidate | Commits | Gate label (seed) | Pairs | Median speedup (b) | Speedup IQR | Wins | Sign p | Pass (a) ratio | 50M digest | Full-day digest | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 4 | A/A: fixed baseline against itself (measurement, no candidate) | base `4158c6e` (binary `3fcb627c`) | `t4-aa` (1) | 10 | -2.7% (ratio 1.027) | -3.6% to -0.6% | B 2/10 (A 8/10) | 0.989 (A side 0.055) | 1.136 | n/a (no code change) | n/a | `gates_use_10`: `N_GATE` = 10 |
| M2 | 4 | Huge-page tunable `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` for B (zero code) | base `4158c6e` (binary `3fcb627c`) | `t4-thp-tunable` (2) | 10 | +7.48% | 5.97% to 10.02% | 10/10 | 0.00098 | 1.109 (no parser change) | n/a (no code change) | n/a | Task 8 trigger fired (>= 3%): attempted; B `anon_huge_kib` 67,584-155,648 |
| A5-t1 | 5 | Tuning: lookahead prefetch at distances {8, 3} (scratch build of `50abb7e` with the constants changed) | `50abb7e` variant | `t5-tune-8-3` (4) | 10 | -2.73% (ratio 1.027) | -7.37% to -0.11% | 3/10 | 0.945 | 0.918 (informational) | n/a (tuning) | n/a | tuning only: not chosen |
| A5-t2 | 5 | Tuning: lookahead prefetch at distances {16, 6} (the designed pair) | `50abb7e` | `t5-tune-16-6` (5) | 10 | +2.75% | 0.10% to 8.51% | 7/10 | 0.172 | 0.930 (informational) | `aded838d21e4a24d` (equal) | n/a | tuning only: not chosen |
| A5-t3 | 5 | Tuning: lookahead prefetch at distances {32, 12} (scratch build; the same code as `80a2e53`) | `50abb7e` variant | `t5-tune-32-12` (6) | 10 | +5.02% | -3.59% to 10.57% | 7/10 | 0.172 | 0.938 (informational) | n/a (tuning) | n/a | tuning only: chosen (best median) |
| A5 | 5 | Lookahead prefetch: map slots 32 frames ahead, pool entry or side entry and best level 12 ahead; pass (c2), pass (d) hooks | `50abb7e`, `80a2e53`; revert `a36b563` | `t5-gate` (7) | 10 | +2.14% | -0.42% to 8.79% | 7/10 | 0.172 | 0.955, A faster 4/10 (`t5-gate-parse`, 8): holds | `aded838d21e4a24d` (equal) | `d8f7171558e11bfb` (equal) | **reverted**: speedup below 3% and 7 < 9 wins. Noisy session: pass (b) 242-331 ns per message, most pairs calib-flagged, `calib_ns` up to 1.7 in `t5-gate-parse` |
| A6 | 6 | Stable level handles: pooled 32-B level nodes with a free list, an 8-B sorted {price, node} index per side (scan 8 from the back, then binary search), `Order.level` | `8bb1a97`; revert `5dfe33a` | `t6-gate` (9) | 10 | +12.99% | 10.08% to 18.02% | 8/10 | 0.0547 | n/a (`itch.hpp` unchanged; informational pass (a) median ratio 0.884) | `aded838d21e4a24d` (equal) | `d8f7171558e11bfb` (equal) | **reverted**: speedup above the 5% threshold but 8 < 9 wins (failed only on the win count; pairs 5 and 8 lost, ratios 1.025 and 1.087). A pass (b) median 191.5 ns, B 165.2 ns; 9 of 10 pairs calib-flagged |

---

### Task 0: Pre-registration (spec and plan)

**Done by its commit** (`docs: pre-register the ITCH book speedup (spec and plan)`).

**Files:** create `docs/specs/2026-11-13-itch-book-speedup-design.md` and this file.

The spec fixes the goal, the measurement method, the A/A rule, the keep gate, the
candidates with hypotheses and thresholds, the trigger of candidate 9, the rejected
ideas, the final confirmation and what gets reported. Both files are committed before
any profile or timing of this track. Later changes are dated, committed amendments.

Acceptance: both files committed in one commit on `perf/itch-book-speedup`; no
measurement of this track exists before it.

### Task 1: Bench tooling, A/B runner, baseline digests and the fixed A binary

**Files:** modify `cpp/bench/bench_itch.cpp`, `cpp/CMakeLists.txt`; create
`cpp/tests/bench_itch_check.cpp`, `scripts/itch_ab.py`, `tests/test_itch_ab.py`.

No production code (`cpp/include`, `cpp/src`, `hft/`) changes in this task.

#### 1a. `hftcore_bench_itch` command line

```
hftcore_bench_itch FILE [--passes LIST] [--repeat N] [--prefix-messages N] [--in-ram]
                        [--digest] [--digest-every N] [--cg-start N --cg-count M]
hftcore_bench_itch --mem-probe
```

- `--passes LIST`: comma-separated subset of `a,b,c`, or `none`. Default `a,b,c` (the
  current behavior). Passes always run in the canonical order `a, b, d, c, c2`
  whatever the order of the list (`d` arrives in Task 3, `c2` in Task 5; until then
  they are usage errors). An unknown name is a usage error.
- `--repeat N` (existing, default 3): runs of passes (a) and (b) (and later (d)) per
  process. Pass (c) runs once.
- `--prefix-messages N` (N >= 1): only the first N frames of the file are used by every
  pass and by the digest. The cut is at the frame boundary after N frames, counting a
  zero-length end-of-session marker as a frame (the same rule as
  `scripts/itch_parity.py`). The span end is found by walking the length prefixes
  before any timing. If the file has fewer than N complete frames: exit 2 with
  `bench_itch: FILE has only K complete frames`.
- **Every walk over the mapping is windowed.** Resident file-backed pages count toward
  RSS, and the day is 10.5 GiB, so any code that reads the mmap (the frame-count walk
  behind `BENCH frames=`, the `--prefix-messages` cut, the `--in-ram` copy if it reads
  the mapping, and the digest pass) uses the existing `Pager` (`prepare` in 256 MiB
  windows, `release_before` behind it, `bench_itch.cpp:261-290`), exactly as passes (a),
  (b) and (c) do. `release_before` is only ever applied to the file mapping, never to
  anonymous memory.
- `--in-ram`: before any pass, the span is copied into an anonymous mapping
  (`mmap(MAP_PRIVATE | MAP_ANONYMOUS)`, then `madvise(MADV_NOHUGEPAGE)`, filled with
  `pread` in 64 MiB pieces so every page is touched). All passes then read that buffer:
  the window pager's `prepare` and `release_before` are skipped entirely (never
  `MADV_DONTNEED` on anonymous memory: it would zero the input). If the span exceeds
  4 GiB: exit 2 with `bench_itch: --in-ram span of B bytes exceeds 4 GiB`.
- `--digest`: after the timed passes, an untimed digest pass (section 1c). `--digest-every
  N` sets the checkpoint interval (default 10,000,000 frames).
- `--cg-start N --cg-count M`: only with `--passes b --repeat 1`; pass (b) splits its
  span at the frame boundaries after N and N + M frames and wraps the middle part in
  `CACHEGRIND_START_INSTRUMENTATION` / `CACHEGRIND_STOP_INSTRUMENTATION` (from
  `<valgrind/cachegrind.h>`, included when `__has_include` finds it; otherwise these
  flags exit 2 with `bench_itch: built without valgrind/cachegrind.h`). Natively the
  macros are no-ops.
- `--mem-probe`: no FILE needed; runs the memory-latency probe (section 1d) and exits.
- Exit status: 0 when every self-check holds, 1 when one fails, 2 for usage or input
  errors.

#### 1b. Output: keep the human-readable lines, add machine lines

Existing human-readable output stays (the November 13 numbers were read from it). Add:

- Pass (c) prints its mean next to the percentiles (the histogram has no mean: keep a
  running sum of the overhead-corrected ticks, overall and per type).
- One header line before the passes:
  ```
  BENCH input=<ram|mmap> span_bytes=<n> frames=<n> prefix_messages=<n|all> passes=<list> repeat=<n>
  ```
- One `RESULT` line per run of pass (a), (b) (and later (d)), printed right after the
  run:
  ```
  RESULT pass=<a|b|d> run=<k> messages=<n> ns_per_msg=<%.3f> cpu_s=<%.6f> wall_s=<%.6f> major_faults=<n> minor_faults=<n> calib_ns=<%.4f> anon_huge_kib=<n> input=<ram|mmap>
  ```
  `ns_per_msg` = `cpu_s * 1e9 / messages` (the CPU-bound sum of the timed spans, the
  published method). `major_faults`/`minor_faults` are the faults inside timed spans.
  `anon_huge_kib` is `AnonHugePages` from `/proc/self/smaps_rollup`, read after the run
  while the run's builder is still alive (0 when the line is missing).
- For pass (c) (and later (c2)), after the pass, one line per row (`all`, `A`, `D`, `U`,
  `E`, `X`):
  ```
  RESULT pass=<c|c2> run=1 type=<all|A|D|U|E|X> n=<n> mean_ns=<%.1f> p50_ns=<%.1f> p99_ns=<%.1f> p999_ns=<%.1f> max_ns=<%.1f> overhead_ns=<%.1f> calib_ns=<%.4f> anon_huge_kib=<n> input=<ram|mmap>
  ```
- One self-check line at the end:
  ```
  SELFCHECK c_matches_b=<yes|no|n/a> a_matches_b=<yes|no|n/a> d_matches_b=<yes|no|n/a> validate=<ok|failed|n/a>
  ```
  `n/a` when a pass that the check needs did not run (`d_matches_b` arrives in Task 3;
  print `n/a` until then). Any `no` or `failed` gives exit status 1.
- `calib_ns`: immediately before each timed run (every run of every pass), run this
  kernel and print nothing but the value in the `RESULT` line:
  ```cpp
  // Dependent multiply chain: tracks the core clock (P/E core, frequency), not memory.
  double calib_ns() {
    std::uint64_t x = 1;
    constexpr std::uint64_t kIters = std::uint64_t{1} << 24;
    const auto t0 = Clock::now();
    for (std::uint64_t i = 0; i < kIters; ++i) {
      x = x * 0x9e3779b97f4a7c15ULL + (x >> 29);
      __asm__ __volatile__("" : "+r"(x));  // keeps the chain from being folded
    }
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    calib_sink = x;  // a file-scope volatile, so the chain is not removed
    return ns / static_cast<double>(kIters);
  }
  ```
  (`__asm__ __volatile__` is accepted by GCC and clang under `-std=c++20 -Wpedantic`.)

#### 1c. The digest (frozen after this task)

The digest pass builds a fresh `ItchBookBuilder`, feeds the span (on mmap through the
windowed `Pager`, releasing pages behind it) in pieces cut at the
frame boundaries after every multiple of `--digest-every` frames (strictly inside the
span) and at the span end, and after each piece appends the state below to one running
64-bit FNV-1a hash (offset basis `0xcbf29ce484222325`, prime `0x100000001b3`, one byte
at a time). Integers are appended little-endian at the stated width. It reads the
builder only through its public API (`stats()`, `stock()`, `book().locates()`,
`book().depth()`, `book().queue()`), so internal layout changes cannot alter it.

At each checkpoint, in this order:

1. `u64` frames fed so far.
2. Stats: `read.messages`, `read.by_type[0..255]` (256 values), `read.unknown_types`,
   `read.malformed`, `read.trailing_bytes`, `read.end_of_session` (as `u64` 0/1),
   `truncated_bytes`, `unknown_refs`, `duplicate_refs`, `overfills`, `invalid`,
   `crossed`, `filtered`, `live_orders`, `peak_live_orders`, `levels`, `peak_levels`;
   all `u64`.
3. Stocks: for every locate 0..65535: `u8` symbol length, the symbol bytes, `u8`
   trading state, `u64` trades, `u64` volume, `u32` last price, `u8` open-cross present,
   `u32` open cross (0 if absent), `u8` close-cross present, `u32` close cross (0 if
   absent).
4. Books: `u64` count of `locates()`; for each locate ascending: `u16` locate; for side
   Buy then Sell: `u64` level count, then for each level best first (`depth(locate,
   side, SIZE_MAX)`): `u32` price, `u64` shares, `u32` orders, `u64` queue length, then
   each `(ref u64, shares u32)` of `queue(locate, side, price)` in FIFO order.

The pass calls `finish()` at the end and prints one line:

```
DIGEST frames=<n> checkpoints=<k> every=<N> fnv1a64=<016x>
```

`k` counts the checkpoints including the end. The digest pass is never timed and does
not affect the `RESULT` lines.

#### 1d. Memory probe (`--mem-probe`)

A dependent pointer chase over a random single-cycle permutation (Sattolo's algorithm,
fixed seed 20261113) with one pointer per 64-B line, for buffer sizes 32 KiB, 256 KiB,
1 MiB, 8 MiB, 32 MiB, 128 MiB and 512 MiB, each with 4 KiB pages (`MADV_NOHUGEPAGE`)
and with huge pages (2 MiB-aligned anonymous mapping, `MADV_HUGEPAGE`). Each probe
touches the buffer once, then times 2^24 loads (at least 4 x the line count). Output, one
line per probe:

```
MEMPROBE bytes=<n> pages=<4k|2m> ns_per_load=<%.2f> anon_huge_kib=<n>
```

#### 1e. ctest `bench_itch_check`

`cpp/tests/bench_itch_check.cpp` (model it on `cpp/tests/itch_replay_check.cpp`):
writes a synthetic BinaryFILE (several stocks; adds, partial and full executions,
cancels, deletes and replaces; live orders and several levels per side remain at the
end; no real data) and runs the bench binary given as `argv[1]`. Register it in
`cpp/CMakeLists.txt` inside `if(HFTCORE_BUILD_TESTS AND HFTCORE_BUILD_BENCH)` as
`add_test(NAME bench_itch_check ...)`. Checks:

- `--passes a,b,c --repeat 2 --digest --digest-every 7` on mmap and with `--in-ram`:
  exit 0; `RESULT` lines for a and b runs 1-2 and for c (all types); `messages=` equals
  the frame count; `SELFCHECK` all `yes`/`ok`; the `DIGEST` line is identical between
  mmap and in-RAM (an in-RAM buffer zeroed by a release would change it).
- `--prefix-messages K` (K inside the file): `frames=K` in `BENCH`, and a `DIGEST`
  different from the whole-file digest (the synthetic book differs at K).
- `--prefix-messages` larger than the file: exit 2.
- `--passes x`: exit 2. `--passes none --digest`: exit 0 with a `DIGEST` line and no
  `RESULT` line.

#### 1f. `scripts/itch_ab.py`

Module docstring; type annotations; standard library only; ruff clean.

```
scripts/itch_ab.py --a BIN --b BIN --file FILE --pairs N --seed S --cpu C --label NAME
                   [--bench-args "ARGS"] [--args-b "ARGS"] [--env-b KEY=VALUE]...
                   [--gate-metric b] [--threshold 0.03] [--aa] [--out DIR]
```

- Defaults: `--bench-args "--in-ram --prefix-messages 50000000 --passes a,b --repeat 1"`,
  `--gate-metric b`, `--threshold 0.03`, `--out .superpowers/sdd/2026-11-13-itch-book-speedup/results`.
- `--pairs` must be even and >= 2. `--cpu` takes one logical CPU number from 0-3 (the
  track's CPUs); anything else exits 2 (`--cpu must be one of 0-3; CPUs 4-5 belong to the
  paper bots`). `--args-b` adds arguments for
  B only (used by opt-in features); `--env-b` (repeatable) sets environment variables
  for B only.
- Order schedule: `orders = ["AB"] * (n // 2) + ["BA"] * (n // 2)`, then
  `random.Random(seed).shuffle(orders)`.
- Each run is one process: `taskset -c CPU BIN FILE <bench-args> [<args-b>]`. Its full
  stdout and stderr go to `<out>/<label>/pair<NN>-<A|B>.log`. A non-zero exit aborts
  the comparison (exit 1) and keeps the logs.
- `<out>/<label>` must not exist yet (exit 2 otherwise): runs are never overwritten.
- Metrics: every pass that has `RESULT pass=<p>` lines with `ns_per_msg` in both A and
  B logs (with `--repeat 1` there is one value per process; with more, use the median
  of the process's runs).
- Statistics per metric, `ratio_i = b_i / a_i`, `speedup_i = 1 - ratio_i`, B wins a
  pair when `b_i < a_i`:
  - median and inclusive quartiles (`statistics.quantiles(..., n=4, method="inclusive")`)
    of A, of B, and of the speedups; median ratio and median speedup;
  - `sign_p = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n` (exact, one-sided);
  - `min_wins(n)` = the smallest k with `P(X >= k) <= 0.011` (9 for 10, 16 for 20).
- `calib_flag` for a pair: `abs(b_calib / a_calib - 1) > 0.05` (pass b's `calib_ns`).
- `--aa`: also apply the A/A rule to the gate metric: `within = 0.97 <= median ratio <=
  1.03`; `sign_passes = wins_b >= min_wins(n) or wins_a >= min_wins(n)`;
  `verdict = gates_use_10` if `within and not sign_passes` else `gates_use_20`.
- Output (stdout and `<out>/<label>/summary.txt`; everything also in
  `<out>/<label>/ab.json`):
  ```
  AB label=<label> pairs=<n> seed=<s> cpu=<c> a=<path> a_sha256=<first 12 hex> b=<path> b_sha256=<first 12 hex> bench_args="<...>" args_b="<...>" env_b="<K=V,...>"
  PAIR <NN> order=<AB|BA> metric=<p> a=<%.3f> b=<%.3f> ratio=<%.5f> speedup=<%.5f> a_calib=<%.4f> b_calib=<%.4f> calib_flag=<0|1> a_huge_kib=<n> b_huge_kib=<n>
  SUMMARY metric=<p> a_median=<%.3f> a_q1=<%.3f> a_q3=<%.3f> b_median=<%.3f> b_q1=<%.3f> b_q3=<%.3f> median_ratio=<%.5f> median_speedup=<%.5f> speedup_q1=<%.5f> speedup_q3=<%.5f> wins=<k>/<n> sign_p=<%.5f> min_wins=<k>
  VALUES metric=<p> a=<v1,v2,...> b=<v1,v2,...>
  GATE metric=<gate> threshold=<%.4f> speedup_ok=<yes|no> wins_ok=<yes|no> pass=<yes|no>
  REGRESSION metric=a median_ratio=<%.5f> limit=1.03 ok=<yes|no>
  AA median_ratio=<%.5f> within=<yes|no> wins_b=<k>/<n> wins_a=<k>/<n> sign_passes=<yes|no> verdict=<gates_use_10|gates_use_20>
  ```
  `PAIR`, `SUMMARY` and `VALUES` lines appear for each metric (values in pair order);
  `REGRESSION` only when metric a exists; `AA` only with `--aa`. Since the amendment of
  2026-11-13 (spec, gate condition 4) the `REGRESSION` line is informational only;
  condition 4 is checked by the gate procedure's step 6. `GATE pass` covers
  gate conditions 1 and 2 only; the fresh-run, pass (a) and digest conditions are
  checked by the task and recorded in the ledger. Exit 0 when the comparison ran,
  whatever the gate says.

#### 1g. Tests first

`tests/test_itch_ab.py` (load the script with `importlib.util.spec_from_file_location`,
like `tests/test_itch_parity_script.py`; no real data, no `hftcore` needed):

- `sign_p(10, 9) == 11 / 1024`, `sign_p(20, 16) == 6196 / 2**20`, `min_wins(10) == 9`,
  `min_wins(20) == 16`.
- The schedule is balanced (n/2 of each order), the same for the same seed, and
  different for at least one pair of seeds.
- `RESULT` parsing: key=value fields, numbers converted, unrelated lines ignored,
  several runs per pass collected.
- Summary statistics on known values: medians, inclusive quartiles, wins, median
  speedup, `calib_flag`.
- The A/A verdict: ratio 1.04 gives `gates_use_20`; 9 of 10 wins for either copy gives
  `gates_use_20`; 5 of 10 wins and ratio 1.00 gives `gates_use_10`.
- `--cpu 4`, `--cpu 5` and `--cpu 7` exit 2 (only 0-3 are accepted); an odd `--pairs`
  exits 2; an existing label directory
  exits 2.
- End to end with two fake bench executables written to `tmp_path` (small Python
  scripts with a shebang printing `RESULT` lines; B 10% faster; B's script prints a
  value that depends on an environment variable): `main([...])` with `--cpu 0` writes
  the logs, `summary.txt` and `ab.json`, `GATE ... pass=yes`, and `--env-b` reaches only
  B.

Write `bench_itch_check` before the bench changes and watch it fail.

#### 1h. Baseline digests and the fixed A binary (after the code is committed)

```bash
# If build/base-src or cpp/build-base already exists, stop: the base is never rebuilt.
mkdir -p "$RES" build/base-src
git archive HEAD:cpp | tar -x -C build/base-src   # snapshot of this commit's cpp/
taskset -c 0-3 cmake -S build/base-src -B cpp/build-base -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
taskset -c 0-3 cmake --build cpp/build-base -j 4 --target hftcore_bench_itch hftcore_itch_replay
sha256sum cpp/build-base/hftcore_bench_itch > "$RES/base-sha256.txt"
git rev-parse HEAD > "$RES/base-commit.txt"
taskset -c 0-3 cpp/build-base/hftcore_bench_itch "$DAY" --in-ram --prefix-messages 50000000 --passes none --digest | tee "$RES/baseline-digest-50m.txt"
/usr/bin/time -v taskset -c 0-3 cpp/build-base/hftcore_bench_itch "$DAY" --passes none --digest 2>"$RES/baseline-digest-full-time.txt" | tee "$RES/baseline-digest-full.txt"
taskset -c 0-3 cpp/build/hftcore_bench_itch "$DAY" --in-ram --prefix-messages 50000000 --passes none --digest   # must equal
```

The digest runs are not timings. Record both `DIGEST` lines, the base commit and the
binary's SHA-256 under "Measurement record" in this file.

**Verification:** the Global Constraints build and test commands (ctest includes
`bench_itch_check` in `cpp/build`, `cpp/build-asan` and `cpp/build-clang`, and in the
GCC 15 container); `tests/test_itch_ab.py` passes; ruff clean.

**Commits:** `feat(cpp): add in-RAM prefix runs, RESULT lines and a book digest to the ITCH bench`;
`feat(scripts): add an interleaved A/B runner for ITCH bench binaries`;
`docs(plan): record the ITCH baseline digests`.

**Acceptance:** the default invocation `hftcore_bench_itch FILE --repeat 3` still runs
passes (a), (b) and (c) with the same human-readable output plus the new lines; the
mmap and in-RAM digests agree on the synthetic file; the 50M digest of `cpp/build`
equals that of `cpp/build-base`; `cpp/build-base` exists and its SHA-256 is recorded;
the full-day digest run's maximum RSS (`/usr/bin/time -v`, "Maximum resident set
size") is below 1 GiB, which shows the windowed release works on the 10.5 GiB file.

### Task 2: Test hardening (no production change)

**Files:** modify `cpp/tests/test_order_book.cpp`, `tests/test_itch_parity.py`.

These tests protect the later structural changes (level nodes, map hashing, direct
ref index). They must pass on the current code.

- **Deep-book randomized model test** (new `TEST_CASE` tagged
  `[order_book][randomized][deep]`, reusing the file's `Model` and `compare_to_model`):
  fixed seed; 2 locates; prices spread over 2,000 ticks around a slowly moving mid, with
  most adds within 20 ticks of the touch and some far away, so each side reaches
  hundreds of levels and new levels are inserted and emptied in the middle and at both
  ends; refs drawn from a live-ref list most of the time (so executes, cancels, deletes
  and replaces mostly hit live orders) and sometimes unknown; fresh refs start near
  2^63 and advance by random gaps of 1 to 2^32, with a few jumps of up to 2^40 and a few
  refs within 1,000 of 2^64 - 1 (never overflowing). `validate()` after every operation,
  `compare_to_model` every 2,000 operations and at the end. Size it so the test takes
  at most 60 s under the ASan Debug build (start from 40,000 operations; record the
  chosen count and the ASan time in the report).
- **Adversarial-ref `OrderMap` test** (`[order_map]`), using the existing
  `colliding_refs(slots, slot, n)` helper (which Task 7 will switch to
  `OrderMap::home_slot`): (1) 4,096 refs on one home slot of a 2^16-slot map (no
  growth): insert all, erase them in a seeded random order, and after every 64 erases
  check every remaining ref is found and erased ones are not; (2) refs `k << 32` for
  k = 1..50,000 (differ only in high bits) through growth; (3) consecutive refs
  1..200,000 through growth, erase the odd ones, re-insert them with new indices, check
  all. `size()` is checked throughout.
- **Parity generator profiles** in `tests/test_itch_parity.py`: give `Generator` a
  profile (a small frozen dataclass: price offset range in ticks, locates used, first
  ref and ref-gap rule). The `default` profile must reproduce today's streams exactly
  for the same seed (assert on a hash of `build(seed)` for two seeds, computed before
  the change). New profiles, 10 seeds each, 16,000 messages, chunked feeding, with and
  without the filter, exactly as the default test:
  - `deep`: locates 1-3, offsets -2..2,000 ticks with most within 20 of the touch;
  - `wide-refs`: fresh refs start at 2^63 + random, gaps 1..2^32, 1% jumps up to 2^48,
    some refs near 2^64 - 1; replaces reuse and collide with refs as today.

**Verification:** Global Constraints build and test commands; `PYTHONPATH=build/hftcore-py
HFT_REQUIRE_HFTCORE=1` pytest on the ITCH test files; ruff clean; 50M digest unchanged
(no production change, so it must be identical).

**Commits:** `test(cpp): add deep-book and adversarial-ref order book tests`;
`test(itch): add deep-price and wide-ref parity profiles`.

**Acceptance:** the new tests pass on the unchanged book in every build (Release,
ASan/UBSan, clang, GCC 15); the default parity streams are unchanged.

### Task 3: Counters build and the ablation pass (d)

**Files:** modify `cpp/CMakeLists.txt`, `cpp/include/hftcore/order_book.hpp`,
`cpp/src/order_book.cpp`, `cpp/bench/bench_itch.cpp`, `.github/workflows/ci.yml`;
create `cpp/tests/test_book_stats.cpp`.

#### 3a. `HFTCORE_BOOK_STATS`

- `option(HFTCORE_BOOK_STATS "Order book counters (slower; off by default)" OFF)`; when
  ON, `target_compile_definitions(hftcore_core PUBLIC HFTCORE_BOOK_STATS=1)`.
- All counter code sits under `#if HFTCORE_BOOK_STATS`; the default build compiles to
  the same code as before (no member, no branch). Verify: the 50M digest is unchanged,
  and `order_book.cpp.o` and `itch_book.cpp.o` under `cpp/build/CMakeFiles/hftcore_core.dir/src/`
  disassemble (`objdump -d --no-show-raw-insn`, ignoring the file-name line) exactly
  like the same objects under `cpp/build-base` (record the check; if the output differs
  for a reason other than this task, explain it).
- When ON: `struct BookStats` in `order_book.hpp` with `Log2Histogram` members and
  scalars, exposed as `const BookStats& OrderBook::book_stats() const`. A
  `Log2Histogram` keeps `count`, `sum`, `max` and 65 buckets: bucket 0 holds the value
  0, bucket k (k >= 1) holds values in [2^(k-1), 2^k).
- Counters (each a histogram unless noted):
  | Name | Recorded value | Where |
  | --- | --- | --- |
  | `level_search_insert` | levels on the side when `lower()` runs | `insert_order` |
  | `level_search_erase` | same | `erase_order` |
  | `level_search_reduce` | same | partial `reduce` (`level_of`) |
  | `level_insert_from_back` | `levels.end() - it` when a new level is inserted | `insert_order` |
  | `level_erase_from_back` | `levels.end() - it - 1` when a level is erased | `erase_order` |
  | `level_memmove_bytes` | bytes moved by that insert or erase (`from_back * sizeof(Level)`) | both |
  | `map_probe_find` | slots inspected, including the final match or empty slot | `OrderMap::find` |
  | `map_probe_insert` | same | `OrderMap::insert` |
  | `map_probe_erase` | slots inspected to find the ref | `OrderMap::erase` |
  | `map_shift_erase` | entries moved by the backward shift | `OrderMap::erase` |
  | `ref_age_find` | `max_ref_added - ref` for finds that hit | book-level finds |
  | `free_reuse_age` | book operations since the reused pool slot was freed | `insert_order` |
  | `map_grow` (scalar) | number of grows and slots rehashed | `OrderMap::grow` |
  | `pool_growth` (scalar) | inserts that appended to the pool (not reused), and pool reallocations (capacity changes) with bytes copied | `insert_order` |
  Map counters live in `OrderMap` (it has no back pointer to the book) and are read
  through `OrderBook::book_stats()`. The ref-age counter needs the largest ref added so
  far, kept in the stats build only; `free_reuse_age` needs a per-pool-entry stamp, kept
  in a separate vector in the stats build only (the `Order` layout does not change).
- The bench, when built with stats, prints after pass (b)'s last run (and the digest
  pass never prints them):
  ```
  BOOK_STATS <name> count=<n> sum=<n> max=<n> log2=<k>:<count>,<k>:<count>,...
  BOOK_STATS map_grow grows=<n> slots_rehashed=<n>
  BOOK_STATS pool_growth appended=<n> reallocations=<n> bytes_copied=<n>
  ```
  Only nonzero buckets are listed.
- `cpp/tests/test_book_stats.cpp`: under `#if HFTCORE_BOOK_STATS`, a small scenario
  with known values (three levels, an insert in the middle, an erase at the back,
  colliding refs with known probe lengths, one reuse of a freed slot) checks the exact
  counts; otherwise one test case that calls `SKIP("built without HFTCORE_BOOK_STATS")`.

#### 3b. Pass (d): map and pool only

A bench-only visitor `MapPoolVisitor` in `bench_itch.cpp` that performs the book's map
and pool work with no levels, no FIFO links, no prints and no symbol filter:

- `A`/`F`: zero shares or a side other than `B`/`S` are ignored; `find(ref)` (duplicate
  check), then a pool slot (LIFO free list, or append), then `insert(ref, index)`, and
  write a 32-B entry `{ref, shares, price, locate, side, prev, next}` (the same layout
  and size as `OrderBook::Order`; `static_assert(sizeof == 32)`).
- `E`/`C`/`X`: `find`; if found, subtract shares (clamp at 0); at 0, `erase(ref)` and free
  the slot.
- `D`: `find`; if found, `erase` and free.
- `U`: `find(ref)`; if found and shares > 0 and (`new_ref == ref` or `find(new_ref)`
  misses): `erase(ref)`, free, take a slot, `insert(new_ref, index)`.
- It uses the real `hftcore::OrderMap` (so map changes in later tasks flow into it) and
  tracks live and peak live entries.

Pass (d) runs `--repeat` times in the canonical order `a, b, d, c, c2`, prints
`RESULT pass=d ...` lines (same format as (a) and (b)) and the human-readable line, and
its self-check `d_matches_b` compares its final live count and peak live count with
pass (b)'s `live_orders` and `peak_live_orders`.

Attribution used by Task 4 and the candidate 9 trigger: `(b) - (d)` = levels, FIFO
links and the feed handler; `(d) - (a)` = map and pool. (Pass (a) also folds every
decoded field into a checksum, which (d) does not, so `(d) - (a)` slightly
understates the map and pool; say so wherever the split is reported.)

#### 3c. CI

In `.github/workflows/ci.yml`, job `cpp`, after the existing ctest step:

```yaml
      - run: cmake -S cpp -B cpp/build-stats -G Ninja -DHFTCORE_BUILD_TESTS=ON -DHFTCORE_BOOK_STATS=ON
      - run: cmake --build cpp/build-stats -j2
      - run: ctest --test-dir cpp/build-stats --output-on-failure
```

**Tests first:** `test_book_stats.cpp` and the `bench_itch_check` additions (`--passes
a,b,d` gives `RESULT pass=d` lines and `d_matches_b=yes`; on a stats build, `BOOK_STATS`
lines appear) before the implementation.

**Verification:** Global Constraints commands including `cpp/build-stats` and the GCC 15
container with `-DHFTCORE_BOOK_STATS=ON`; 50M digest unchanged in both the default and
the stats build.

**Commits:** `feat(cpp): add opt-in order book counters`;
`feat(cpp): add a map-and-pool ablation pass to the ITCH bench`;
`ci: build and test the order book counters`.

**Acceptance:** default-build object code unchanged; counters exact on the scenario
test; `d_matches_b=yes` on the synthetic file; CI file updated.

### Task 4: Profiling session (measurement only) and the candidate order

**Files:** modify this plan (sections "Execution order", "Measurement record", "Attempt
ledger") and `docs/project-history.md`. No code changes; if a bug turns up, stop and
report it.

Before starting: `git status` clean; `pgrep -af "[h]ft trade"` (note the bots, do not
touch them); record `lscpu`, `lscpu -C`, `uname -r`, `g++ --version`,
`cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag}`, `free -m` into
`$RES/t4-env.txt`. Build `cpp/build-fp`:

```bash
taskset -c 0-3 cmake -S cpp -B cpp/build-fp -G Ninja -DHFTCORE_BUILD_TESTS=OFF \
  -DCMAKE_CXX_FLAGS="-g -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer"
taskset -c 0-3 cmake --build cpp/build-fp -j 4 --target hftcore_bench_itch
```

Then, one at a time (seeds continue the track's sequence; record each in the ledger):

1. **A/A** (first measurement of the track):
   `scripts/itch_ab.py --a cpp/build-base/hftcore_bench_itch --b cpp/build-base/hftcore_bench_itch --file "$DAY" --pairs 10 --seed 1 --cpu 2 --label t4-aa --aa`.
   Its `AA verdict` sets `N_GATE` (10 or 20) for every later gate.
2. **Huge-page tunable** (zero code): `--a cpp/build-base/... --b cpp/build-base/...
   --env-b GLIBC_TUNABLES=glibc.malloc.hugetlb=1 --pairs N_GATE --seed 2 --label
   t4-thp-tunable`. Record the median speedup, wins and B's `anon_huge_kib` (nonzero
   shows the tunable took effect). This decides whether Task 8 is attempted
   (median speedup >= 3%).
3. **Ablation:** `--a cpp/build/... --b cpp/build/... --bench-args "--in-ram
   --prefix-messages 50000000 --passes a,b,d --repeat 1" --pairs 10 --seed 3 --label
   t4-ablation`. Use the medians of all 20 processes per pass: parse = (a),
   map + pool = (d) - (a), levels + links + builder = (b) - (d).
4. **Counters:** `taskset -c 2 cpp/build-stats/hftcore_bench_itch "$DAY" --passes b
   --repeat 1 | tee "$RES/t4-stats-full.txt"` (full day, mmap) and the same with
   `--in-ram --prefix-messages 50000000` into `$RES/t4-stats-50m.txt`.
5. **perf** (`PERF=/usr/lib/linux-tools/6.8.0-149-generic/perf`; WSL2 has no hardware
   counters, so only the user-space software clock):
   `taskset -c 2 $PERF record -e cpu-clock:u --call-graph fp -F 4000 -o "$RES/t4-perf.data"
   -- cpp/build-fp/hftcore_bench_itch "$DAY" --in-ram --prefix-messages 50000000 --passes b
   --repeat 1`, then `$PERF report -i "$RES/t4-perf.data" --no-children --sort symbol
   --stdio` (top 25 symbols) and `$PERF annotate -i "$RES/t4-perf.data" --stdio` for the
   top 5 symbols, into `$RES/t4-perf-*.txt`.
6. **Cachegrind** on messages 20M-30M:
   `taskset -c 2 valgrind --tool=cachegrind --cache-sim=yes --instr-at-start=no
   --I1=32768,8,64 --D1=49152,12,64 --LL=12582912,12,64
   --cachegrind-out-file="$RES/t4-cg.out" cpp/build-fp/hftcore_bench_itch "$DAY" --in-ram
   --prefix-messages 30000000 --passes b --repeat 1 --cg-start 20000000 --cg-count 10000000`,
   then `cg_annotate "$RES/t4-cg.out"`. Report per message (divide by 10,000,000):
   instructions, D1 read and write misses, LL read and write misses, overall and for the
   top functions. Cachegrind models no L2, TLB or hardware prefetcher; say so.
7. **Memory probe:** `taskset -c 2 cpp/build/hftcore_bench_itch --mem-probe`.

Write into "Measurement record":

- the A/A line and `N_GATE`; the tunable result;
- an attribution table (`Component | Measure | ns/msg or % | Source`): parse, map +
  pool, levels + links + builder, total (b); perf shares of the top symbols; Cachegrind
  misses per message; counter summaries (median and p90 level-search size per site,
  memmove bytes per message, mean probes per find/insert/erase, the share of
  successful lookups with ref age < 2^22, free-list reuse share, map grows and pool
  reallocations); memory probe latencies at 8 MiB, 32 MiB and 512 MiB with 4 KiB and
  2 MiB pages.

Then amend "Execution order": order the candidates by the estimated ns per message each
can remove, writing the estimate and its basis next to each (for example, prefetch:
the share of time waiting on map, pool and level misses, from Cachegrind misses per
message times the probe latency; level handles: the level-search and memmove share
from the counters). Ties keep the provisional order. Candidates may be marked "not
attempted" here only with a measured bound below their keep threshold (for example
presizing, if map grows and pool reallocations bound its effect below 3%) or a trigger
that did not fire (Task 8 if the tunable gave < 3%). Candidate 9's trigger is evaluated
at the start of Task 10, not here; record the ref-age share now since it does not
depend on the code.

Also add a dated experiment row to the experiments table in `docs/project-history.md`
(next number after the ITCH order book row 23), marked "in progress": the idea (profile
and speed up the ITCH book behind a pre-registered A/B gate), the method (spec link,
the gate), the A/A result and the attribution in one line each, and "Result: in
progress; completed in Task 12".

**Commit** (plan and history together):
`docs: record the ITCH book profile and fix the candidate order`.

**Acceptance:** every command above ran (or its failure is recorded with the reason);
`N_GATE` fixed; the execution order and its reasoning are committed before any
candidate is coded.

### Task 5: Candidate - lookahead software prefetch

**Files:** modify `cpp/include/hftcore/itch.hpp`, `cpp/include/hftcore/itch_book.hpp`,
`cpp/src/itch_book.cpp`, `cpp/include/hftcore/order_book.hpp`, `cpp/src/order_book.cpp`,
`cpp/bench/bench_itch.cpp`; tests in `cpp/tests/test_itch.cpp`,
`cpp/tests/test_itch_book.cpp`.

**Hypothesis (spec, candidate 1):** consecutive messages' cache misses do not overlap;
prefetching the map slot about 16 frames ahead and the pool entry and level about 6
frames ahead overlaps them. Expected -30 to -60%. Keep threshold: median speedup >= 3%,
min wins of `N_GATE`, gate condition 4 as amended on 2026-11-13 (this task changes
`itch.hpp`: identical pass (a) disassembly, or no regression in the dedicated pass (a)
A/B; step 6), digests.

**Design note (Task 4 profile, 2026-11-13; the design is unchanged):** Cachegrind counts
0.193 LL read misses per message in `OrderMap::erase`, plausibly on the next slot line
that its backward-shift scan reads; a prefetch of the home slot does not reach them (low
confidence: Cachegrind models no hardware prefetcher, which may fetch that line anyway).

**Gate procedure** (the same in every candidate task; `N_GATE` and the seed
sequence are in this plan's "Execution order" and ledger; `<N>` is this task's
number):

1. Before coding: `git status`; build the A binary of this candidate from the current
   commit (the last kept state):
   ```bash
   # Scratch of this track only. Delete the old build dir too: the snapshot's files
   # carry the commit time as mtime, so Ninja could keep stale objects.
   rm -rf build/prev-src cpp/build-prev
   mkdir -p build/prev-src && git archive HEAD:cpp | tar -x -C build/prev-src
   taskset -c 0-3 cmake -S build/prev-src -B cpp/build-prev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
   taskset -c 0-3 cmake --build cpp/build-prev -j 4 --target hftcore_bench_itch
   ```
2. Tests first, then the change; all Global Constraints builds and tests green;
   50M digest equal to the baseline. Commit (`perf(cpp): ...`).
3. Tuning runs, if any, are labeled `t<N>-tune-<variant>` and never decide.
4. Decision run on the frozen code with a new seed:
   `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --pairs N_GATE --seed <next> --cpu 2 --threshold <T> --label t<N>-gate[-<item>]`
   with `<T>` this candidate's keep threshold (0.03, or 0.05 for the level handles and the
   windowed index); add `--args-b` for opt-in features.
5. Full-day digest of `cpp/build` equal to the baseline.
6. Keep only if `GATE pass=yes` (computed with that `--threshold`), both digests match,
   and, when `itch.hpp` changed, gate condition 4 (amended 2026-11-13; see the spec)
   holds by (i) or (ii):
   (i) pass (a)'s parser code is identical in the A and B binaries. Compare every
   function that contains the checksum visitor's (non-prefetching) `parse_binary_file`
   path: `dispatch<ChecksumVisitor>` and `main` (where `run_pass<ChecksumVisitor>` and
   its parse loop are inlined; if `nm -C` lists `run_pass<...ChecksumVisitor...>` or
   `parse_binary_file<...ChecksumVisitor...>` as functions of their own, compare those
   instead of `main`), ignoring addresses and branch, call and RIP-relative offsets; a
   missing symbol counts as different:
   ```bash
   norm() { objdump -d --no-show-raw-insn --disassemble="$2" "$1" | sed -n '/^[0-9a-f]* <.*>:$/,$p' |
     sed -E 's/^ *[0-9a-f]+:[[:space:]]*//; s/^[0-9a-f]+ </</; s/[0-9a-f]+ <([^>]*)>/<\1>/g; s/[[:space:]]*#.*$//; s/0x[0-9a-f]+\(%rip\)/RIP/g'; }
   for s in _ZN7hftcore4itch8dispatchIN12_GLOBAL__N_115ChecksumVisitorEEENS0_11FrameResultEPKhmRT_ main; do
     a=$(norm cpp/build-prev/hftcore_bench_itch "$s"); b=$(norm cpp/build/hftcore_bench_itch "$s")
     if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "identical: $s"; else echo "DIFFERS: $s"; fi
   done
   ```
   (ii) If anything differs: a dedicated pass (a) A/B on the frozen code with the next
   seed, `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --bench-args "--in-ram --prefix-messages 50000000 --passes a --repeat 5" --gate-metric a --pairs N_GATE --seed <next> --cpu 2 --label t<N>-gate-parse[-<item>]`
   (`--gate-metric a` because the run has no pass (b); its `GATE` line is not used).
   Condition 4 fails only if its median pass (a) ratio is above 1.03 **and** A is faster
   (`PAIR ... metric=a` lines with `ratio` above 1) in at least the minimum wins of
   `N_GATE` pairs (9 of 10).
   The `REGRESSION` line of `itch_ab.py` is informational only. Otherwise:
   `git revert --no-commit <sha> && git commit -m "revert: drop <candidate> (median speedup X.X%, wins k/n, sign p P)"`.
7. Add the ledger row (and tuning rows) to this file:
   `docs(plan): record attempt <ID>`.
8. Also report the cumulative effect against `cpp/build-base` (informational, the same
   command with `--a cpp/build-base/...` and its own seed and label) only when kept.

**Design:**

- In `itch.hpp`, an optional visitor capability:
  ```cpp
  // Optional lookahead hooks: a visitor that defines both is called with complete frames
  // ahead of the one being dispatched. The hooks must not change observable state.
  template <class V>
  concept PrefetchingVisitor = requires(V& v, const std::uint8_t* body, std::size_t length) {
    v.prefetch_far(body, length);
    v.prefetch_near(body, length);
  };
  inline constexpr std::size_t kPrefetchFar = 16;   // frames ahead: map slot
  inline constexpr std::size_t kPrefetchNear = 6;   // frames ahead: pool entry and level
  ```
  `parse_binary_file` keeps its current loop for other visitors (`if constexpr`), so
  pass (a) is unaffected by construction. For a prefetching visitor it runs a second
  cursor up to `kPrefetchFar` frames ahead, remembering the last `kPrefetchFar` body
  pointers and lengths in a small ring: before dispatching frame i it calls
  `prefetch_far` on frame i + far and `prefetch_near` on frame i + near. The lookahead
  cursor advances only over frames whose 2-byte prefix and whole body lie inside the
  span and whose length is nonzero; it stops at the end-of-session marker or an
  incomplete frame. It never reads past the span.
- `ItchBookBuilder::prefetch_far(body, length)`: when `length ==
  itch::message_length(type)` and the type is `A`, `F`, `E`, `C`, `X`, `D` or `U`, read the
  ref at body offset 11 (and for `U` the new ref at offset 19) and call
  `book_.prefetch_slot(ref)` (`__builtin_prefetch` of the ref's home slot).
  `prefetch_near(body, length)`: for `E`, `C`, `X`, `D`, `U`, `book_.prefetch_order(ref)`
  does a read-only lookup (`OrderMap::peek(ref)`, which records no counters in the stats
  build) and prefetches the pool entry and, if candidate 2 is already kept, its level
  node; for `A`/`F` it prefetches the locate's side entry and, only when that side has
  at least one level, the address of its last (best) level (never `data() + size() - 1`
  on an empty vector).
- The map may grow and levels may move between a prefetch and the message it served:
  the prefetched address is then merely useless. `__builtin_prefetch` never faults.
- Pass (c2) in the bench: the same hand-driven walk as pass (c), but before timing frame
  i it issues `prefetch_far` for frame i + far and `prefetch_near` for frame i + near
  outside the timed region. `RESULT pass=c2 ...` lines as for (c). Add a
  `--passes c2` check to `bench_itch_check`.
- If kept, give pass (d)'s visitor the same stage 1 (map slot) and stage 2 (pool entry)
  prefetches, so its map + pool attribution stays like-for-like for the candidate 9
  trigger.

**Tests first:**

- `test_itch.cpp`: a recording prefetching visitor over a stream of 40 frames sees
  `prefetch_far` for frames 16..39 and `prefetch_near` for 6..39 (each once, in order)
  and every frame dispatched exactly as without hooks; the same with a truncated tail
  and with an end-of-session marker (no hook call on or after them); a buffer allocated
  with exactly the stream's size (ASan catches any over-read); one-byte chunked
  feeding through `ItchBookBuilder` gives identical books.
- `test_itch_book.cpp`: a builder fed the same random stream with and without the hooks
  (call the hooks directly on frames ahead) has identical books, stocks and stats, and
  the stats build's counters are unchanged by the hooks.

**Tuning:** at most three distance pairs as tuning runs (`{8,3}`, `{16,6}`, `{32,12}`),
10 pairs each; the chosen pair then goes through the fresh decision run.

**Commit:** `perf(cpp): prefetch the map, pool and level of upcoming ITCH messages`
(and the ledger commit; a revert commit if it fails).

### Task 6: Candidate - stable level handles

**Files:** modify `cpp/include/hftcore/order_book.hpp`, `cpp/src/order_book.cpp` (and,
if candidate 1 was kept, the `prefetch_order` level prefetch); tests in
`cpp/tests/test_order_book.cpp`.

**Hypothesis (spec, candidate 2):** the level re-search on every erase and partial
reduce (`order_book.cpp:149` and `:186` today) and the 32-B memmoves cost a large share;
stable handles remove the re-search and shrink the moved data 4x. Expected -10 to -30%.
Keep threshold: **median speedup >= 5%**, min wins of `N_GATE`, digests (50M and full
day).


**Gate procedure** (the same in every candidate task; `N_GATE` and the seed
sequence are in this plan's "Execution order" and ledger; `<N>` is this task's
number):

1. Before coding: `git status`; build the A binary of this candidate from the current
   commit (the last kept state):
   ```bash
   # Scratch of this track only. Delete the old build dir too: the snapshot's files
   # carry the commit time as mtime, so Ninja could keep stale objects.
   rm -rf build/prev-src cpp/build-prev
   mkdir -p build/prev-src && git archive HEAD:cpp | tar -x -C build/prev-src
   taskset -c 0-3 cmake -S build/prev-src -B cpp/build-prev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
   taskset -c 0-3 cmake --build cpp/build-prev -j 4 --target hftcore_bench_itch
   ```
2. Tests first, then the change; all Global Constraints builds and tests green;
   50M digest equal to the baseline. Commit (`perf(cpp): ...`).
3. Tuning runs, if any, are labeled `t<N>-tune-<variant>` and never decide.
4. Decision run on the frozen code with a new seed:
   `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --pairs N_GATE --seed <next> --cpu 2 --threshold <T> --label t<N>-gate[-<item>]`
   with `<T>` this candidate's keep threshold (0.03, or 0.05 for the level handles and the
   windowed index); add `--args-b` for opt-in features.
5. Full-day digest of `cpp/build` equal to the baseline.
6. Keep only if `GATE pass=yes` (computed with that `--threshold`), both digests match,
   and, when `itch.hpp` changed, gate condition 4 (amended 2026-11-13; see the spec)
   holds by (i) or (ii):
   (i) pass (a)'s parser code is identical in the A and B binaries. Compare every
   function that contains the checksum visitor's (non-prefetching) `parse_binary_file`
   path: `dispatch<ChecksumVisitor>` and `main` (where `run_pass<ChecksumVisitor>` and
   its parse loop are inlined; if `nm -C` lists `run_pass<...ChecksumVisitor...>` or
   `parse_binary_file<...ChecksumVisitor...>` as functions of their own, compare those
   instead of `main`), ignoring addresses and branch, call and RIP-relative offsets; a
   missing symbol counts as different:
   ```bash
   norm() { objdump -d --no-show-raw-insn --disassemble="$2" "$1" | sed -n '/^[0-9a-f]* <.*>:$/,$p' |
     sed -E 's/^ *[0-9a-f]+:[[:space:]]*//; s/^[0-9a-f]+ </</; s/[0-9a-f]+ <([^>]*)>/<\1>/g; s/[[:space:]]*#.*$//; s/0x[0-9a-f]+\(%rip\)/RIP/g'; }
   for s in _ZN7hftcore4itch8dispatchIN12_GLOBAL__N_115ChecksumVisitorEEENS0_11FrameResultEPKhmRT_ main; do
     a=$(norm cpp/build-prev/hftcore_bench_itch "$s"); b=$(norm cpp/build/hftcore_bench_itch "$s")
     if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "identical: $s"; else echo "DIFFERS: $s"; fi
   done
   ```
   (ii) If anything differs: a dedicated pass (a) A/B on the frozen code with the next
   seed, `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --bench-args "--in-ram --prefix-messages 50000000 --passes a --repeat 5" --gate-metric a --pairs N_GATE --seed <next> --cpu 2 --label t<N>-gate-parse[-<item>]`
   (`--gate-metric a` because the run has no pass (b); its `GATE` line is not used).
   Condition 4 fails only if its median pass (a) ratio is above 1.03 **and** A is faster
   (`PAIR ... metric=a` lines with `ratio` above 1) in at least the minimum wins of
   `N_GATE` pairs (9 of 10).
   The `REGRESSION` line of `itch_ab.py` is informational only. Otherwise:
   `git revert --no-commit <sha> && git commit -m "revert: drop <candidate> (median speedup X.X%, wins k/n, sign p P)"`.
7. Add the ledger row (and tuning rows) to this file:
   `docs(plan): record attempt <ID>`.
8. Also report the cumulative effect against `cpp/build-base` (informational, the same
   command with `--a cpp/build-base/...` and its own seed and label) only when kept.

**Design:**

- Level nodes in a pool: `struct LevelNode { std::uint32_t price; std::uint32_t orders;
  std::uint64_t shares; std::uint32_t head; std::uint32_t tail; std::uint32_t next_free;
  std::uint32_t pad; }` (32 B, `static_assert`), with a free list. Nodes are referenced by
  `std::uint32_t` index only, never by pointer or reference across an operation that can
  grow the pool.
- Per side an index `std::vector<LevelRef>` with `struct LevelRef { std::uint32_t price;
  std::uint32_t node; }` (8 B), sorted with the best price at the back (bids ascending,
  asks descending). Searching for a price scans linearly from the back for up to 8
  entries, then binary-searches the rest (the constant 8 is fixed; changing it is
  tuning).
- `Order` gains `std::uint32_t level` (the node index) in its 4 spare bytes; it stays
  32 B (`static_assert`).
- A node is created when a price gets its first order and freed when its last order
  leaves, exactly where levels are inserted and erased today, so `levels()` and
  `peak_levels()` are unchanged. Erasing an order or reducing it uses `Order.level`
  directly; only a level that empties needs the index search to remove its entry.
- `best`, `depth`, `queue`, `crossed`, `locates` keep their signatures and results.
- `validate()` adds: each side's index strictly sorted with the best at the back; every
  index entry names a live node with the same price; live nodes equal `levels()`; every
  order's `level` is the node whose queue holds it; free nodes are on the node free list
  and referenced by no index entry; live plus free nodes equal the node pool size.
- If `HFTCORE_BOOK_STATS` counters reference the old level vectors, update them to the
  new structure (search sizes, memmove bytes of index entries) and keep their names.

**Tests first:** the Task 2 deep-book test and the existing randomized test must pass
with the new `validate()`; add a test that grows the node pool (thousands of levels on
one side) while orders are live and then erases and reduces orders at old levels; add a
test that a level freed and recreated at the same price keeps FIFO semantics.

**Commit:** `perf(cpp): give ITCH book levels stable pooled nodes and an 8-byte index`.

### Task 7: Candidate - locality-preserving map hash

**Files:** modify `cpp/include/hftcore/order_book.hpp`, `cpp/src/order_book.cpp`,
`cpp/tests/test_order_book.cpp`.

**Hypothesis (spec, candidate 3):** refs are assigned in increasing order; keeping each
aligned group of 16 consecutive refs in one 256-B run of slots turns most add probes
into hits on a recently touched line and page. Expected 0 to -15% (uncertain). Keep
threshold: median speedup >= 3%, min wins of `N_GATE`, digests.


**Gate procedure** (the same in every candidate task; `N_GATE` and the seed
sequence are in this plan's "Execution order" and ledger; `<N>` is this task's
number):

1. Before coding: `git status`; build the A binary of this candidate from the current
   commit (the last kept state):
   ```bash
   # Scratch of this track only. Delete the old build dir too: the snapshot's files
   # carry the commit time as mtime, so Ninja could keep stale objects.
   rm -rf build/prev-src cpp/build-prev
   mkdir -p build/prev-src && git archive HEAD:cpp | tar -x -C build/prev-src
   taskset -c 0-3 cmake -S build/prev-src -B cpp/build-prev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
   taskset -c 0-3 cmake --build cpp/build-prev -j 4 --target hftcore_bench_itch
   ```
2. Tests first, then the change; all Global Constraints builds and tests green;
   50M digest equal to the baseline. Commit (`perf(cpp): ...`).
3. Tuning runs, if any, are labeled `t<N>-tune-<variant>` and never decide.
4. Decision run on the frozen code with a new seed:
   `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --pairs N_GATE --seed <next> --cpu 2 --threshold <T> --label t<N>-gate[-<item>]`
   with `<T>` this candidate's keep threshold (0.03, or 0.05 for the level handles and the
   windowed index); add `--args-b` for opt-in features.
5. Full-day digest of `cpp/build` equal to the baseline.
6. Keep only if `GATE pass=yes` (computed with that `--threshold`), both digests match,
   and, when `itch.hpp` changed, gate condition 4 (amended 2026-11-13; see the spec)
   holds by (i) or (ii):
   (i) pass (a)'s parser code is identical in the A and B binaries. Compare every
   function that contains the checksum visitor's (non-prefetching) `parse_binary_file`
   path: `dispatch<ChecksumVisitor>` and `main` (where `run_pass<ChecksumVisitor>` and
   its parse loop are inlined; if `nm -C` lists `run_pass<...ChecksumVisitor...>` or
   `parse_binary_file<...ChecksumVisitor...>` as functions of their own, compare those
   instead of `main`), ignoring addresses and branch, call and RIP-relative offsets; a
   missing symbol counts as different:
   ```bash
   norm() { objdump -d --no-show-raw-insn --disassemble="$2" "$1" | sed -n '/^[0-9a-f]* <.*>:$/,$p' |
     sed -E 's/^ *[0-9a-f]+:[[:space:]]*//; s/^[0-9a-f]+ </</; s/[0-9a-f]+ <([^>]*)>/<\1>/g; s/[[:space:]]*#.*$//; s/0x[0-9a-f]+\(%rip\)/RIP/g'; }
   for s in _ZN7hftcore4itch8dispatchIN12_GLOBAL__N_115ChecksumVisitorEEENS0_11FrameResultEPKhmRT_ main; do
     a=$(norm cpp/build-prev/hftcore_bench_itch "$s"); b=$(norm cpp/build/hftcore_bench_itch "$s")
     if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "identical: $s"; else echo "DIFFERS: $s"; fi
   done
   ```
   (ii) If anything differs: a dedicated pass (a) A/B on the frozen code with the next
   seed, `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --bench-args "--in-ram --prefix-messages 50000000 --passes a --repeat 5" --gate-metric a --pairs N_GATE --seed <next> --cpu 2 --label t<N>-gate-parse[-<item>]`
   (`--gate-metric a` because the run has no pass (b); its `GATE` line is not used).
   Condition 4 fails only if its median pass (a) ratio is above 1.03 **and** A is faster
   (`PAIR ... metric=a` lines with `ratio` above 1) in at least the minimum wins of
   `N_GATE` pairs (9 of 10).
   The `REGRESSION` line of `itch_ab.py` is informational only. Otherwise:
   `git revert --no-commit <sha> && git commit -m "revert: drop <candidate> (median speedup X.X%, wins k/n, sign p P)"`.
7. Add the ledger row (and tuning rows) to this file:
   `docs(plan): record attempt <ID>`.
8. Also report the cumulative effect against `cpp/build-base` (informational, the same
   command with `--a cpp/build-base/...` and its own seed and label) only when kept.

**Design:**

- `static std::size_t OrderMap::home_slot(std::uint64_t ref, std::size_t mask) noexcept`
  (public, so tests can build collisions):
  `return ((detail::mix(ref >> 4) << 4) | (ref & 15)) & mask;`. Every use of the old
  `home()` (insert, find, erase, the backward-shift test, grow) uses it.
- `std::string OrderMap::validate() const` (public): every occupied slot is reachable
  from its `home_slot` without crossing an empty slot; occupied slots equal `size()`; no
  ref appears twice. `OrderBook::validate()` calls it.
- In `cpp/tests/test_order_book.cpp`, `colliding_refs` computes homes with
  `OrderMap::home_slot(r, slots - 1)`; the collision, wrap-around, growth and
  adversarial tests then exercise the new hash. Add a test that 16 consecutive aligned
  refs land in one 16-slot run of an empty map.
- Record the stats build's probe-length histograms (find, insert, erase) on the 50M
  prefix before and after in the ledger row's notes.

**Commit:** `perf(cpp): keep consecutive ITCH order refs in the same map slot run`.

### Task 8: Candidate - huge pages (conditional)

**Files:** create `cpp/include/hftcore/huge_page_allocator.hpp`; modify
`cpp/include/hftcore/order_book.hpp`, `cpp/src/order_book.cpp`, `cpp/CMakeLists.txt`
(only if a source file is needed); tests in `cpp/tests/test_order_book.cpp`.

**Trigger:** attempted only if the Task 4 tunable A/B (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`)
gave a median speedup of at least 3%. Otherwise add the ledger row "not attempted:
tunable A/B gave X.X%" and stop.

**Hypothesis (spec, candidate 4):** page walks are a large part of each miss (8 MiB TLB
reach against about 150 MiB). Expected: about the tunable result. Keep threshold:
median speedup >= 3%, min wins of `N_GATE`, digests, and the full-day replay RSS below
1 GiB.


**Gate procedure** (the same in every candidate task; `N_GATE` and the seed
sequence are in this plan's "Execution order" and ledger; `<N>` is this task's
number):

1. Before coding: `git status`; build the A binary of this candidate from the current
   commit (the last kept state):
   ```bash
   # Scratch of this track only. Delete the old build dir too: the snapshot's files
   # carry the commit time as mtime, so Ninja could keep stale objects.
   rm -rf build/prev-src cpp/build-prev
   mkdir -p build/prev-src && git archive HEAD:cpp | tar -x -C build/prev-src
   taskset -c 0-3 cmake -S build/prev-src -B cpp/build-prev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
   taskset -c 0-3 cmake --build cpp/build-prev -j 4 --target hftcore_bench_itch
   ```
2. Tests first, then the change; all Global Constraints builds and tests green;
   50M digest equal to the baseline. Commit (`perf(cpp): ...`).
3. Tuning runs, if any, are labeled `t<N>-tune-<variant>` and never decide.
4. Decision run on the frozen code with a new seed:
   `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --pairs N_GATE --seed <next> --cpu 2 --threshold <T> --label t<N>-gate[-<item>]`
   with `<T>` this candidate's keep threshold (0.03, or 0.05 for the level handles and the
   windowed index); add `--args-b` for opt-in features.
5. Full-day digest of `cpp/build` equal to the baseline.
6. Keep only if `GATE pass=yes` (computed with that `--threshold`), both digests match,
   and, when `itch.hpp` changed, gate condition 4 (amended 2026-11-13; see the spec)
   holds by (i) or (ii):
   (i) pass (a)'s parser code is identical in the A and B binaries. Compare every
   function that contains the checksum visitor's (non-prefetching) `parse_binary_file`
   path: `dispatch<ChecksumVisitor>` and `main` (where `run_pass<ChecksumVisitor>` and
   its parse loop are inlined; if `nm -C` lists `run_pass<...ChecksumVisitor...>` or
   `parse_binary_file<...ChecksumVisitor...>` as functions of their own, compare those
   instead of `main`), ignoring addresses and branch, call and RIP-relative offsets; a
   missing symbol counts as different:
   ```bash
   norm() { objdump -d --no-show-raw-insn --disassemble="$2" "$1" | sed -n '/^[0-9a-f]* <.*>:$/,$p' |
     sed -E 's/^ *[0-9a-f]+:[[:space:]]*//; s/^[0-9a-f]+ </</; s/[0-9a-f]+ <([^>]*)>/<\1>/g; s/[[:space:]]*#.*$//; s/0x[0-9a-f]+\(%rip\)/RIP/g'; }
   for s in _ZN7hftcore4itch8dispatchIN12_GLOBAL__N_115ChecksumVisitorEEENS0_11FrameResultEPKhmRT_ main; do
     a=$(norm cpp/build-prev/hftcore_bench_itch "$s"); b=$(norm cpp/build/hftcore_bench_itch "$s")
     if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "identical: $s"; else echo "DIFFERS: $s"; fi
   done
   ```
   (ii) If anything differs: a dedicated pass (a) A/B on the frozen code with the next
   seed, `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --bench-args "--in-ram --prefix-messages 50000000 --passes a --repeat 5" --gate-metric a --pairs N_GATE --seed <next> --cpu 2 --label t<N>-gate-parse[-<item>]`
   (`--gate-metric a` because the run has no pass (b); its `GATE` line is not used).
   Condition 4 fails only if its median pass (a) ratio is above 1.03 **and** A is faster
   (`PAIR ... metric=a` lines with `ratio` above 1) in at least the minimum wins of
   `N_GATE` pairs (9 of 10).
   The `REGRESSION` line of `itch_ab.py` is informational only. Otherwise:
   `git revert --no-commit <sha> && git commit -m "revert: drop <candidate> (median speedup X.X%, wins k/n, sign p P)"`.
7. Add the ledger row (and tuning rows) to this file:
   `docs(plan): record attempt <ID>`.
8. Also report the cumulative effect against `cpp/build-base` (informational, the same
   command with `--a cpp/build-base/...` and its own seed and label) only when kept.

**Design:** `template <class T> class HugePageAllocator` (standard allocator
requirements, equality always true): allocations of at least 2 MiB are 2 MiB-aligned
anonymous mappings (`mmap` of the size rounded up to 2 MiB, aligned by over-mapping and
trimming, then `madvise(MADV_HUGEPAGE)`) released with `munmap`; smaller ones use
`::operator new`/`delete`. Where `MADV_HUGEPAGE` is not defined it is a plain allocator.
Used for the map's slot vector, the order pool and the level node pool (if candidate 2
was kept). Report `anon_huge_kib` from the gate's `RESULT` lines and the replay's
`/usr/bin/time -v` maximum RSS.

**Tests first:** allocator unit tests (alignment of large allocations, small ones work,
vector growth across the 2 MiB boundary keeps contents); the whole suite under ASan
(ASan must still see the mapped memory as valid).

**Commit:** `perf(cpp): back the ITCH book's large arrays with transparent huge pages`.

### Task 9: Candidates - single-probe map API, hot per-locate header, opt-in presizing

Three items, each a separate attempt with its own commit, decision run and ledger row,
in this order (unless Task 4 reordered or dropped one): 9a, 9b, 9c. A failed item is
reverted before the next starts; each item's A binary is the state after the previous
item.

**Files:** `cpp/include/hftcore/order_book.hpp`, `cpp/src/order_book.cpp`,
`cpp/include/hftcore/itch_book.hpp`, `cpp/src/itch_book.cpp`, `cpp/bench/bench_itch.cpp`
(9c), `cpp/bench/itch_replay.cpp` (9c), `cpp/tests/test_order_book.cpp`,
`cpp/tests/test_itch_book.cpp`.

Run the gate procedure below once per item. Keep threshold for each:
median speedup >= 3%, min wins of `N_GATE`, digests.

**Gate procedure** (the same in every candidate task; `N_GATE` and the seed
sequence are in this plan's "Execution order" and ledger; `<N>` is this task's
number):

1. Before coding: `git status`; build the A binary of this candidate from the current
   commit (the last kept state):
   ```bash
   # Scratch of this track only. Delete the old build dir too: the snapshot's files
   # carry the commit time as mtime, so Ninja could keep stale objects.
   rm -rf build/prev-src cpp/build-prev
   mkdir -p build/prev-src && git archive HEAD:cpp | tar -x -C build/prev-src
   taskset -c 0-3 cmake -S build/prev-src -B cpp/build-prev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
   taskset -c 0-3 cmake --build cpp/build-prev -j 4 --target hftcore_bench_itch
   ```
2. Tests first, then the change; all Global Constraints builds and tests green;
   50M digest equal to the baseline. Commit (`perf(cpp): ...`).
3. Tuning runs, if any, are labeled `t<N>-tune-<variant>` and never decide.
4. Decision run on the frozen code with a new seed:
   `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --pairs N_GATE --seed <next> --cpu 2 --threshold <T> --label t<N>-gate[-<item>]`
   with `<T>` this candidate's keep threshold (0.03, or 0.05 for the level handles and the
   windowed index); add `--args-b` for opt-in features.
5. Full-day digest of `cpp/build` equal to the baseline.
6. Keep only if `GATE pass=yes` (computed with that `--threshold`), both digests match,
   and, when `itch.hpp` changed, gate condition 4 (amended 2026-11-13; see the spec)
   holds by (i) or (ii):
   (i) pass (a)'s parser code is identical in the A and B binaries. Compare every
   function that contains the checksum visitor's (non-prefetching) `parse_binary_file`
   path: `dispatch<ChecksumVisitor>` and `main` (where `run_pass<ChecksumVisitor>` and
   its parse loop are inlined; if `nm -C` lists `run_pass<...ChecksumVisitor...>` or
   `parse_binary_file<...ChecksumVisitor...>` as functions of their own, compare those
   instead of `main`), ignoring addresses and branch, call and RIP-relative offsets; a
   missing symbol counts as different:
   ```bash
   norm() { objdump -d --no-show-raw-insn --disassemble="$2" "$1" | sed -n '/^[0-9a-f]* <.*>:$/,$p' |
     sed -E 's/^ *[0-9a-f]+:[[:space:]]*//; s/^[0-9a-f]+ </</; s/[0-9a-f]+ <([^>]*)>/<\1>/g; s/[[:space:]]*#.*$//; s/0x[0-9a-f]+\(%rip\)/RIP/g'; }
   for s in _ZN7hftcore4itch8dispatchIN12_GLOBAL__N_115ChecksumVisitorEEENS0_11FrameResultEPKhmRT_ main; do
     a=$(norm cpp/build-prev/hftcore_bench_itch "$s"); b=$(norm cpp/build/hftcore_bench_itch "$s")
     if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "identical: $s"; else echo "DIFFERS: $s"; fi
   done
   ```
   (ii) If anything differs: a dedicated pass (a) A/B on the frozen code with the next
   seed, `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --bench-args "--in-ram --prefix-messages 50000000 --passes a --repeat 5" --gate-metric a --pairs N_GATE --seed <next> --cpu 2 --label t<N>-gate-parse[-<item>]`
   (`--gate-metric a` because the run has no pass (b); its `GATE` line is not used).
   Condition 4 fails only if its median pass (a) ratio is above 1.03 **and** A is faster
   (`PAIR ... metric=a` lines with `ratio` above 1) in at least the minimum wins of
   `N_GATE` pairs (9 of 10).
   The `REGRESSION` line of `itch_ab.py` is informational only. Otherwise:
   `git revert --no-commit <sha> && git commit -m "revert: drop <candidate> (median speedup X.X%, wins k/n, sign p P)"`.
7. Add the ledger row (and tuning rows) to this file:
   `docs(plan): record attempt <ID>`.
8. Also report the cumulative effect against `cpp/build-base` (informational, the same
   command with `--a cpp/build-base/...` and its own seed and label) only when kept.

**9a. Single-probe map API** (spec candidate 5; expected -1 to -5%):

```cpp
static constexpr std::size_t kNoSlot = ~std::size_t{0};
std::size_t find_slot(std::uint64_t ref) const;     // slot holding ref, or kNoSlot
std::uint32_t index_at(std::size_t slot) const;     // pool index stored in that slot
void erase_at(std::size_t slot);                    // backward-shift delete from that slot
// Inserts ref -> index unless present; grows only when it actually inserts (a
// duplicate never changes slots()). Returns {slot, inserted}.
std::pair<std::size_t, bool> insert_if_absent(std::uint64_t ref, std::uint32_t index);
```

`add` uses `insert_if_absent` with the index the pool would hand out next (the free
list head or the pool size), taking the pool slot only when inserted. `reduce` and
`remove` use `find_slot` and, when the order goes, `erase_at` on that slot (no other
map change happens in between). `replace`: `find_slot(ref)`, `find(new_ref)` when it
differs, `erase_at`, then one insert (3 probes instead of 4). `find`, `insert`,
`erase` stay for other callers and tests. Tests first: `erase_at` from the start,
middle and end of a collision chain and across the wrap; a duplicate
`insert_if_absent` changes neither `size()` nor `slots()`; the stats counters (if
built) count the new probes. Commit: `perf(cpp): probe the ITCH order map once per add`.

**9b. Hot per-locate header** (spec candidate 6; expected -1 to -5%): a separate
65,536-entry array of `struct BestPrices { std::uint32_t bid; std::uint32_t ask;
std::uint8_t has_bid; std::uint8_t has_ask; }` updated whenever the back of a side
changes (a new best level, the best level emptied); `crossed(locate)` reads only it.
`validate()` checks it against the sides. Tests first: crossed and locked books, the
best level emptied on each side, a side emptied completely. Commit:
`perf(cpp): cache each stock's best prices for the crossed-book check`.

**9c. Opt-in presizing** (spec candidate 7; expected < 1%; Task 4 may have marked it
"not attempted"): `void OrderBook::reserve(std::size_t orders, std::size_t levels)` and
`void ItchBookBuilder::reserve(std::size_t orders, std::size_t levels)`; the map gets
`bit_ceil(2 * orders)` slots, the pools reserve. Default behavior unchanged (no call =
no reserve). Bench flags `--reserve-orders N --reserve-levels M` (default 0 = off),
replay flags likewise. Decision run with `--args-b "--reserve-orders 2000000
--reserve-levels 800000"` (above the day's 1,742,866 peak orders and 707,130 peak
levels). Tests first: a reserved book behaves exactly like an unreserved one on the
randomized stream (same `depth`, `queue`, peaks; `validate()` ok). Commit:
`feat(cpp): let ITCH book callers reserve order and level capacity`.

### Task 10: Candidates - inlining or LTO, then triggered candidate 9

**Files:** `cpp/CMakeLists.txt`, `cpp/pyproject.toml` (only if the module needs a
define), possibly `cpp/include/hftcore/order_book.hpp` and `cpp/src/order_book.cpp`;
tests as listed.

Run the gate procedure below once per attempt.

**Gate procedure** (the same in every candidate task; `N_GATE` and the seed
sequence are in this plan's "Execution order" and ledger; `<N>` is this task's
number):

1. Before coding: `git status`; build the A binary of this candidate from the current
   commit (the last kept state):
   ```bash
   # Scratch of this track only. Delete the old build dir too: the snapshot's files
   # carry the commit time as mtime, so Ninja could keep stale objects.
   rm -rf build/prev-src cpp/build-prev
   mkdir -p build/prev-src && git archive HEAD:cpp | tar -x -C build/prev-src
   taskset -c 0-3 cmake -S build/prev-src -B cpp/build-prev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHFTCORE_BUILD_TESTS=OFF
   taskset -c 0-3 cmake --build cpp/build-prev -j 4 --target hftcore_bench_itch
   ```
2. Tests first, then the change; all Global Constraints builds and tests green;
   50M digest equal to the baseline. Commit (`perf(cpp): ...`).
3. Tuning runs, if any, are labeled `t<N>-tune-<variant>` and never decide.
4. Decision run on the frozen code with a new seed:
   `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --pairs N_GATE --seed <next> --cpu 2 --threshold <T> --label t<N>-gate[-<item>]`
   with `<T>` this candidate's keep threshold (0.03, or 0.05 for the level handles and the
   windowed index); add `--args-b` for opt-in features.
5. Full-day digest of `cpp/build` equal to the baseline.
6. Keep only if `GATE pass=yes` (computed with that `--threshold`), both digests match,
   and, when `itch.hpp` changed, gate condition 4 (amended 2026-11-13; see the spec)
   holds by (i) or (ii):
   (i) pass (a)'s parser code is identical in the A and B binaries. Compare every
   function that contains the checksum visitor's (non-prefetching) `parse_binary_file`
   path: `dispatch<ChecksumVisitor>` and `main` (where `run_pass<ChecksumVisitor>` and
   its parse loop are inlined; if `nm -C` lists `run_pass<...ChecksumVisitor...>` or
   `parse_binary_file<...ChecksumVisitor...>` as functions of their own, compare those
   instead of `main`), ignoring addresses and branch, call and RIP-relative offsets; a
   missing symbol counts as different:
   ```bash
   norm() { objdump -d --no-show-raw-insn --disassemble="$2" "$1" | sed -n '/^[0-9a-f]* <.*>:$/,$p' |
     sed -E 's/^ *[0-9a-f]+:[[:space:]]*//; s/^[0-9a-f]+ </</; s/[0-9a-f]+ <([^>]*)>/<\1>/g; s/[[:space:]]*#.*$//; s/0x[0-9a-f]+\(%rip\)/RIP/g'; }
   for s in _ZN7hftcore4itch8dispatchIN12_GLOBAL__N_115ChecksumVisitorEEENS0_11FrameResultEPKhmRT_ main; do
     a=$(norm cpp/build-prev/hftcore_bench_itch "$s"); b=$(norm cpp/build/hftcore_bench_itch "$s")
     if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "identical: $s"; else echo "DIFFERS: $s"; fi
   done
   ```
   (ii) If anything differs: a dedicated pass (a) A/B on the frozen code with the next
   seed, `scripts/itch_ab.py --a cpp/build-prev/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" --bench-args "--in-ram --prefix-messages 50000000 --passes a --repeat 5" --gate-metric a --pairs N_GATE --seed <next> --cpu 2 --label t<N>-gate-parse[-<item>]`
   (`--gate-metric a` because the run has no pass (b); its `GATE` line is not used).
   Condition 4 fails only if its median pass (a) ratio is above 1.03 **and** A is faster
   (`PAIR ... metric=a` lines with `ratio` above 1) in at least the minimum wins of
   `N_GATE` pairs (9 of 10).
   The `REGRESSION` line of `itch_ab.py` is informational only. Otherwise:
   `git revert --no-commit <sha> && git commit -m "revert: drop <candidate> (median speedup X.X%, wins k/n, sign p P)"`.
7. Add the ledger row (and tuning rows) to this file:
   `docs(plan): record attempt <ID>`.
8. Also report the cumulative effect against `cpp/build-base` (informational, the same
   command with `--a cpp/build-base/...` and its own seed and label) only when kept.

**10a. LTO** (spec candidate 8; expected -2 to -10%; threshold >= 3%):
`option(HFTCORE_LTO "Link-time optimization for Release builds" OFF)`; when ON,
`include(CheckIPOSupported)` and `check_ipo_supported(RESULT ok OUTPUT why)`; if
supported, set `INTERPROCEDURAL_OPTIMIZATION ON` on `hftcore_core`, the benches, the
tests and the Python module, else print `why` and continue without it. Decision run
with B configured `-DHFTCORE_LTO=ON` (A is the previous state without it).

The `-ffp-contract=off` check, recorded in the ledger notes. The normal build targets
baseline x86-64, which has no FMA instructions, so a zero count there proves nothing.
The check therefore uses an extra LTO build for x86-64-v3 (which has FMA), where a
dropped `-ffp-contract=off` would show up as `vfmadd`-family instructions, plus a
positive control showing that the same code and grep do find them when contraction is
allowed:

```bash
FMA='vfmadd\|vfmsub\|vfnmadd\|vfnmsub'
# 1. LTO build for x86-64-v3 (check only; never measured or shipped): every count must be 0
taskset -c 0-3 cmake -S cpp -B cpp/build-lto-v3 -G Ninja -DHFTCORE_BUILD_TESTS=ON \
  -DHFTCORE_LTO=ON -DCMAKE_CXX_FLAGS="-march=x86-64-v3"
taskset -c 0-3 cmake --build cpp/build-lto-v3 -j 4
for f in cpp/build-lto-v3/hftcore_tests cpp/build-lto-v3/hftcore_bench_itch; do
  printf '%s %s\n' "$f" "$(objdump -d --no-show-raw-insn "$f" | grep -c "$FMA")"
done
# 2. Positive control: the library's floating-point units compiled for x86-64-v3 with
#    contraction allowed must contain FMA instructions (count > 0); with
#    -ffp-contract=off the same command must give 0.
for mode in fast off; do
  n=0
  for src in cpp/src/features.cpp cpp/src/market_engine.cpp cpp/src/bar_aggregator.cpp; do
    g++ -std=c++20 -O3 -march=x86-64-v3 -ffp-contract=$mode -Icpp/include -c "$src" -o "$RES/fma-control.o"
    n=$((n + $(objdump -d --no-show-raw-insn "$RES/fma-control.o" | grep -c "$FMA")))
  done
  echo "control ffp-contract=$mode fma_instructions=$n"
done
rm -f "$RES/fma-control.o"
# 3. Engine and ITCH parity on the LTO module (default target)
CMAKE_ARGS="-DHFTCORE_LTO=ON" taskset -c 0-3 ../../.venv/bin/python -m pip install -q \
  --no-deps --upgrade --target build/hftcore-py ./cpp
PYTHONPATH=build/hftcore-py HFT_REQUIRE_HFTCORE=1 HFT_ENGINE=cpp taskset -c 0-3 \
  ../../.venv/bin/python -m pytest -q tests/test_engine_parity.py tests/test_itch_parity.py
```

The check passes only if step 1 gives 0 for every binary, step 2 gives a positive count
for `fast` and 0 for `off`, and step 3 passes. If a control source does not compile on
its own, use the library's other floating-point sources (those that use `double`) and
record which. If kept, flip the default to ON, run the GCC 15 container and
the clang build with it (clang LTO needs a linker plugin; if `check_ipo_supported`
fails there, the build must still succeed without LTO), and confirm CI's Python job
still builds the module. If LTO fails its gate or is unsupported, **10b.
header-inlined hot path**: move the bodies of `OrderMap::find/insert/erase`,
`OrderBook::add/execute/cancel/remove/replace/reduce/insert_order/erase_order` and
`crossed` into an `inline` section of `order_book.hpp` (or
`cpp/include/hftcore/order_book_inline.hpp` included at its end), and gate that
instead. If 10a is kept, 10b is "not attempted: LTO already inlines across units".
Commits: `perf(cpp): build hftcore with link-time optimization` or
`perf(cpp): inline the ITCH book hot path into the feed handler`.

**10c. Candidate 9 trigger** (pre-registered; evaluate before coding anything for it):

```bash
scripts/itch_ab.py --a cpp/build/hftcore_bench_itch --b cpp/build/hftcore_bench_itch --file "$DAY" \
  --bench-args "--in-ram --prefix-messages 50000000 --passes a,b,d --repeat 1" \
  --pairs 10 --seed <next> --cpu 2 --label t10-trigger
```

`share = (median (d) - median (a)) / median (b)` over all 20 processes (pass (d) must use
the current `OrderMap` and, if candidate 1 was kept, its prefetches; check before
running). The ref-age share is the Task 4 full-day value (successful lookups with
`max_ref_added - ref < 2^22`). Fires only if `share >= 0.20` **and** the ref-age share
`>= 0.80`. Record both numbers in the ledger either way. If it does not fire: rows
"not attempted" for the windowed index and for smaller entries, with the two values.

**10d. Windowed direct ref index** (if fired; threshold **>= 5%**): a direct array of
2^22 `std::uint32_t` pool indices addressed by `ref & (2^22 - 1)`, valid for refs in
`(max_ref - 2^22, max_ref]`; older live refs live in the existing `OrderMap` as a
fallback. When `max_ref` advances, live entries whose ref leaves the window move to the
fallback (a jump of more than 2^22 moves every live entry). Lookups try the window when
the ref is inside it, else the map. Duplicate detection must consider both. Exactly the
same results as today for any ref sequence: the Task 2 wide-ref and jumping-ref tests
(C++ and parity profiles) are the main guard; add tests for a ref leaving the window
while live, a jump larger than the window, and refs near 2^64 - 1. `validate()` checks
that no ref is in both places and every live order is found exactly once. Commit:
`perf(cpp): index recent ITCH order refs directly`.

**10e. Smaller `Order` or `Slot`** (if fired, after 10d; threshold >= 3%): either an
8-B map slot (32-bit ref fingerprint plus 32-bit index, the full ref confirmed in the
pool entry) or an `Order` of at most 24 B. Tests: colliding fingerprints (refs equal in
the fingerprint bits) are told apart; `static_assert` on the new sizes. Commit:
`perf(cpp): shrink the ITCH order map slots` (or `... order entries`).

### Task 11: Final measurement (measurement only)

**Files:** modify this plan ("Measurement record"); results in `$RES/t11-*`.

No code changes. Run on the final branch state, one process at a time, nothing else
on CPUs 0-3. Rebuild `cpp/build` and `build/hftcore-py` from the final commit first;
`cpp/build-base` is used as built in Task 1 (check its SHA-256 against
`$RES/base-sha256.txt`).

1. **Original full-day method, interleaved** base, final, final, base:
   ```bash
   taskset -c 2 cpp/build-base/hftcore_bench_itch "$DAY" --repeat 3 > "$RES/t11-full-1-base.txt"
   taskset -c 2 cpp/build/hftcore_bench_itch "$DAY" --repeat 3 --passes a,b,c[,c2] > "$RES/t11-full-2-final.txt"
   taskset -c 2 cpp/build/hftcore_bench_itch "$DAY" --repeat 3 --passes a,b,c[,c2] > "$RES/t11-full-3-final.txt"
   taskset -c 2 cpp/build-base/hftcore_bench_itch "$DAY" --repeat 3 > "$RES/t11-full-4-base.txt"
   ```
   (`c2` only if prefetch was kept; any opt-in flags kept by Task 9c are passed to the
   final binary and named in the table.) Report every per-run value, the medians and the
   means (total timed time over the runs) of (a) and (b) per binary, pass (c) mean and
   percentiles for `all`, `A`, `D`, `U`, `E`, `X`, pass (c2) likewise, the major faults
   inside timed spans, and the self-checks.
2. **In-RAM A/B**, base against final: `scripts/itch_ab.py --a cpp/build-base/... --b
   cpp/build/... --pairs N_GATE --seed <next> --cpu 2 --label t11-final` (default bench
   args, plus `--args-b` for kept opt-in flags). Deviation from the approved plan, which
   said 10 pairs: this uses `N_GATE` pairs, which is the same when `N_GATE` is 10 and
   stricter when the A/A test set it to 20.
3. **Memory and validation:**
   `/usr/bin/time -v taskset -c 2 cpp/build/hftcore_itch_replay "$DAY"` (maximum RSS must
   be below 1 GiB; record it with the counters) and
   `taskset -c 2 cpp/build/hftcore_itch_replay --validate-every 10000000 "$DAY"` (all
   validations pass; 37 expected).
4. **Parity:** `PYTHONPATH=build/hftcore-py taskset -c 0-3 ../../.venv/bin/python
   scripts/itch_parity.py "$DAY" --messages 5000000` and `--messages 50000000` (record
   `/usr/bin/time -v` maximum RSS of the 50M run); 0 mismatches.
5. **Digests:** 50M and full day equal to the baseline.
6. **Builds:** all Global Constraints builds (GCC 13 Release, ASan/UBSan, clang, GCC 15
   container, counters build) warning-free and green; record compiler versions.

Goal verdict, computed the November 13 way: the final binary's pass (b) means and
medians on the full day against 120 ns per message. Write a final table and the verdict
into "Measurement record".

**Commit:** `docs(plan): record the final ITCH book measurement`.

**Acceptance:** every item above ran and is recorded (a failure is recorded as a
failure, not hidden); the verdict follows from the numbers.

### Task 12: Documentation, review and merge

**Files:** modify `docs/performance-results.md`, `docs/project-history.md`,
`cpp/README.md`, `README.md`, `AGENTS.md`, `docs/specs/2026-11-13-itch-book-speedup-design.md`
(status line), and `docs/architecture.md` only if the book's structure changed (level
nodes, direct index).

- `docs/performance-results.md`: a new dated section after the November 13 ITCH
  section, which stays unchanged: method (gate runs, A/A, keep gate, final method),
  the attribution table, the attempt ledger (kept, failed and not attempted, with
  numbers), the final table, the goal verdict (met or not met; if missed, what the
  attribution says remains), verification, environment and limitations, reproduce
  commands. Every number from the plan's "Measurement record" and ledger.
- `docs/project-history.md`: complete the "in progress" experiment row that Task 4
  added (result, decision, link to the results section; keep its date and number), and
  add a goals-table row if the goal statement changed.
- `cpp/README.md`: the bench flags (`--passes`, `--prefix-messages`, `--in-ram`,
  `--digest`, `--digest-every`, `--mem-probe`, `--cg-start`/`--cg-count`, kept opt-in
  flags), `HFTCORE_BOOK_STATS` (and `HFTCORE_LTO` if added), and `scripts/itch_ab.py`.
- `README.md`: the engineering-highlights line with the new measured numbers.
- `AGENTS.md`: the `itch_ab.py` command and ownership of `scripts/itch_ab.py`.
- Spec status line: `done (<date>): goal met` or `done (<date>): goal not met`, with a
  link to the results section.

Then: a whole-branch review (`superpowers:requesting-code-review`), fix its critical
findings, merge to `master`, push, and confirm the CI run on `master` is green
(`gh run list --branch master --limit 1`). No raw data, perf data or Cachegrind output in
any commit (`git diff --stat master...` before merging).

**Commit:** `docs: record the ITCH book speedup results`.

**Acceptance:** docs match the recorded numbers; review findings addressed; CI green on
`master`.
