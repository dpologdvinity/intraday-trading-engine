# Profiling and speeding up the ITCH order book (design and pre-registration)

Date: 2026-11-13. Status: approved (owner, 2026-11-13); pre-registered before any
measurement.

This document fixes the goal, the measurement method, the keep/drop gate, the
candidate changes with their hypotheses and thresholds, and what gets reported. It is
committed before any profile or timing of this track is taken. Changes to it after
measurement starts are amendments: dated, committed, and listed in the results.

## Why and goal

The [ITCH order book](2026-11-13-itch-order-book-design.md) was merged with one of its
three goals missed. On the 2019-01-30 sample day (368,366,634 messages, one core of the
shared WSL2 laptop), the published results
([performance results](../performance-results.md#nasdaq-itch-50-order-book-november-13-2026))
are:

| Measure (2026-11-13) | Run 1 | Run 2 | Goal |
| --- | ---: | ---: | --- |
| (a) parse only, mean of 3 | 21.6 ns/msg | 18.5 ns/msg | <= 25 ns: met |
| (b) parse plus full book, mean of 3 | 441.5 ns/msg | 375.7 ns/msg | <= 120 ns: **not met** |
| (b) median of 3 | 444.4 ns/msg | 320.7 ns/msg | |
| (b) per-run values | 444.4, 422.3, 457.8 | 296.7, 509.9, 320.7 | |
| (c) one-message latency p50, all messages | 445.7 ns | 315.6 ns | |
| Peak RSS (`hftcore_itch_replay`, `/usr/bin/time -v`, one run) | 173,616 kB | | < 1 GiB: met |

Goal of this track: find where the full-book time goes, reduce it with changes that
pass a pre-registered A/B gate, keep the C++ book bit-identical to the Python
reference, and measure the result against the unchanged goal (parse plus full book
at or below 120 ns per message, mean, one core, the same day and method). The result
is published whether the goal is met or missed. The November 13 section stays
published as it is; the new numbers go into a new dated section next to it.

## What the code suggests (hypotheses, not findings)

Checked against the code at the start of this track (commit 11b50a0). None of this has
been measured yet; Task 4 of the plan profiles it.

- **Working set about 150 MiB.** Peak live orders were 1,742,866 and peak levels
  707,130. The order map holds `{ref, index}` slots of 16 B and doubles when
  `size + 1 > slots / 2`, so it reaches 2^22 slots = 64 MiB. The order pool is a
  `std::vector<Order>` of 32-B entries (28 B used) with a LIFO free list: about 53 MiB
  in use at the peak (64 MiB capacity). Levels are 32-B entries (28 B used): about
  22 MiB at the peak. The per-locate side array (65,536 x 56 B) and the stock array
  (65,536 entries) add a few MiB. The L3 is 12 MiB and the second-level TLB reaches
  about 8 MiB with 4 KiB pages (2,048 entries), so most first touches of a message's
  order, slot or level miss the caches and need a page walk.
- **Serial dependent misses per message.** Every book message hashes its ref to a
  random map slot (`OrderMap::find`, `order_book.cpp:33`), then reads the pool entry
  the slot names, then works on the level.
  - Re-searches: `erase_order` binary-searches the side's level vector again
    (`order_book.cpp:149`), and a partial `reduce` does the same through `level_of`
    (`order_book.cpp:186`, defined at `:105`), although the level was known when the
    order was inserted. Every `D`, `E`, `C`, `X` and `U` pays one.
  - Repeated probes: `add` probes the map twice (`find` at `:174`, `insert` at `:120`).
    `replace` probes it four times when the new ref differs from the old one (`find`
    at `:215`, `find(new_ref)` at `:218`, `erase` at `:165` through `erase_order`,
    `insert` at `:120` through `insert_order`), three times when they are equal. The
    later probes often hit a line that is already cached, so part of their cost is
    instructions and the hash itself.
  - Memmoves: a new level is inserted into a sorted `std::vector<Level>`
    (`levels.insert`, `:130`) and an emptied one erased (`levels.erase`, `:162`); every
    32-B level behind it moves. Deep books pay more.
- **Little overlap between messages.** Throughput looks like one message's latency:
  pass (c) p50 is 315.6 ns against a pass (b) mean of 375.7 ns in run 2 (445.7 against
  441.5 in run 1). If the core overlapped the misses of consecutive messages, the
  pass (b) mean per message would sit well below the single-message median. This is
  suggestive only (pass (c) serializes with `lfence` and its mean is not yet
  reported), but it makes software prefetch of upcoming messages the top candidate.
- **No cross-translation-unit inlining.** `itch_book.cpp` calls `OrderBook::add`,
  `execute`, `cancel`, `remove`, `replace` and `crossed` in `order_book.cpp`, and
  `cpp/CMakeLists.txt` enables no link-time optimization.
- **Parsing is small.** On the means, parsing is 21.6 of 441.5 ns (run 1) and 18.5 of
  375.7 ns (run 2), so the book side is about 95% of pass (b). Even the largest pass (a)
  value (22.4 ns) against the smallest pass (b) value (296.7 ns) leaves the book at least
  92%.

Tooling on this machine (checked 2026-11-13; nothing was timed):

- WSL2 exposes no hardware performance counters. `perf_event_paranoid` is 2, so
  user-space software sampling works: `perf record -e cpu-clock:u` with
  `/usr/lib/linux-tools/6.8.0-149-generic/perf` (perf 6.8.12).
- Valgrind 3.22.0 with Cachegrind, including the `CACHEGRIND_START_INSTRUMENTATION`
  client requests and `--instr-at-start=no`. Cache simulation is off by default in this
  version and must be enabled with `--cache-sim=yes`. Cachegrind models I1, D1 and the
  last-level cache only (no L2, no TLB, no hardware prefetcher).
- Cache geometry (`lscpu -C`, P-core values as exposed by WSL2): L1d 48 KiB 12-way,
  L1i 32 KiB 8-way, L2 1.25 MiB 10-way, L3 12 MiB 12-way, 64-B lines. WSL2 presents 6
  cores x 2 threads with P-core caches although the i7-1265U has 2 P-cores and 8
  E-cores, so a pinned logical CPU may run on either kind.
- Transparent huge pages are in `madvise` mode. glibc 2.39 supports the
  `glibc.malloc.hugetlb=1` tunable (madvise huge pages for malloc).
- A docker `gcc:15` image (GCC 15.3.0, the CI compiler) is available; it has no cmake
  or ninja, which the build installs inside the container. clang 18.1.3 and g++ 13.3.0
  are installed locally.

## Measurement method

### Tooling (built before any measurement)

- `hftcore_bench_itch` gains `--passes`, `--prefix-messages N`, `--in-ram`,
  machine-readable `RESULT` lines, a per-run `calib_ns` kernel, the `AnonHugePages`
  figure, the mean of pass (c), `--digest` (a hash of every book, FIFO queue, stock
  and counter, computed outside timing), `--mem-probe` and `--cg-start` (Cachegrind
  markers). The exact formats are in the plan (Task 1).
- `scripts/itch_ab.py` runs interleaved A/B comparisons of two bench binaries and
  computes paired ratios and the sign test (`--env-b` sets environment variables for
  B only).
- A counters build (`-DHFTCORE_BOOK_STATS=ON`, off by default) and an ablation pass (d)
  with the map and pool but no levels (Task 3).

### Gate runs

- Input: the first 50,000,000 messages of the 2019-01-30 day, copied into anonymous
  memory before any pass (`--in-ram --prefix-messages 50000000`), so no input page
  fault can land in a timed span. The book's own memory growth still faults inside
  timed spans, as it does in production. The in-RAM buffer is excluded from huge pages
  (`MADV_NOHUGEPAGE`), so huge-page experiments only change the book's memory.
- Each process runs passes (a) and (b) once (`--passes a,b --repeat 1`). The metric is
  the pass (b) CPU-bound mean ns per message; pass (a) is recorded for the parser
  regression check.
- A and B alternate in pairs. Each pair's order (A then B, or B then A) comes from a
  seeded shuffle with exactly half of each order. One run per process, every process
  pinned with `taskset -c 2`. CPUs 4-5 run the paper bots and are never used.
- The A binary of a candidate's gate is built from the commit the candidate starts
  from (the last kept state), from a `git archive` snapshot, so later source edits
  cannot change it. The fixed baseline `cpp/build-base` (built once from the Task 1
  commit, never rebuilt) is used for the A/A test, the huge-page tunable test and the
  final comparison.
- Every run reports its value, and each A/B reports the median, the interquartile
  range (inclusive quartiles), every value in pair order, and each run's `calib_ns`
  (ns per iteration of a fixed dependent-multiply chain run just before the timed
  pass; it tracks the core's clock, for example P-core against E-core or a frequency
  change). `calib_ns` is reported, a pair whose two `calib_ns` differ by more than 5%
  is flagged, and no value is rescaled or dropped because of it.
- No run is discarded. A process that fails aborts the comparison; its logs are kept,
  the comparison is recorded as failed, and it is repeated under a new label and seed.
  Seeds are 1, 2, 3, ... in invocation order over the whole track and never reused.
- Nothing else of this track runs on CPUs 0-3 during a gate (no builds, no tests).
  Logical CPUs 2 and 3 are SMT siblings of one core (`lscpu -e`: both core 1), so CPU 3
  must stay idle too; `itch_ab.py` accepts only CPUs 0-3.

### A/A test (first measurement)

The fixed baseline against itself, 10 pairs. If the median paired ratio B/A falls
outside 0.97-1.03, or the sign test passes in either direction (one copy faster in at
least 9 of 10 pairs), then every later gate uses 20 pairs instead of 10. The A/A test
is not repeated and nothing escalates beyond 20 pairs; if the noise is still larger,
the results say so.

### Keep gate

A candidate is kept only if all five conditions hold:

1. The median paired speedup, `1 - B/A` of the pass (b) ns per message, is at least 3%
   (at least 5% for the stable level handles and the windowed direct ref index).
2. B is faster (strictly lower ns per message) in at least 9 of 10 pairs. This is a
   one-sided sign test at p <= 0.011 (P(X >= 9 | n = 10, 1/2) = 11/1024 = 0.0107).
   When 20 pairs apply, the same threshold requires **at least 16 of 20** pairs
   (P(X >= 16 | n = 20, 1/2) = 6,196/1,048,576 = 0.0059; 15 of 20 gives 0.0207, which
   fails). The approved plan gave only the 9-of-10 rule; 16 of 20 is the extension to 20
   pairs at the same significance level (the smallest win count with p <= 0.011).
3. The result holds on fresh runs after any tuning. Runs used to choose a parameter
   (for example a prefetch distance) are labeled tuning runs and never decide. The
   decision is one new A/B with a new seed on the frozen code.
4. When `cpp/include/hftcore/itch.hpp` changes, the parser does not regress
   (amended 2026-11-13, see below). The condition holds if either
   (i) pass (a)'s parser code is identical in the A and B bench binaries: the
   disassembly (`objdump -d --no-show-raw-insn`, addresses and branch, call and
   RIP-relative offsets ignored) of every function that contains pass (a)'s
   `parse_binary_file` instantiation, the non-prefetching path of the checksum visitor
   (today `dispatch<ChecksumVisitor>`, and `main`, into which `run_pass<ChecksumVisitor>`
   and its parse loop are inlined), is the same; or
   (ii) a dedicated pass (a) A/B with `N_GATE` pairs, five runs per process
   (`--passes a --repeat 5`, each process's value the median of its runs) and its own
   new seed does not show a regression: it fails only if the median pass (a) ratio B/A
   is above 1.03 **and** A is faster (strictly lower ns per message) in at least the
   minimum win count of pairs (9 of 10, or 16 of 20).
5. The full-day book digest equals the baseline digest (and the 50M-message digest
   does too).

A candidate that fails any condition is reverted.

**Amendment, 2026-11-13 (condition 4, after the A/A test).** As registered, condition 4
compared the median pass (a) ratio of the decision run with 1.03. The A/A test and
the other two runs of Task 4 compared identical binaries and gave pass (a) median
ratios of 1.136 (`t4-aa`), 1.109 (`t4-thp-tunable`) and 1.045 (`t4-ablation`): one
pass (a) run (about 0.5 s) varies by more than the limit, so the condition would
reject even a change that leaves the parser untouched. It was replaced by the
two-way check above on 2026-11-13, from that A/A data, before any candidate was coded
or gated (the only candidate-related measurement so far was Task 4's zero-code
huge-page tunable test, which does not involve condition 4). From then on, the
`REGRESSION` line that `scripts/itch_ab.py` prints is informational only and decides
nothing.

### Attempt ledger

- Every attempt is committed before its gate (`perf(cpp): ...`). A failed attempt is
  then reverted in its own commit whose message carries the numbers (median speedup,
  wins, sign p), so the code stays in the history.
- The plan file keeps an attempt ledger table: attempt id, task, candidate, commits,
  gate label and seed, pairs, median speedup and its IQR, wins, sign p, the pass (a) check,
  50M and full-day digest checks, decision. Tuning runs are listed as tuning rows.
- A candidate that is not attempted is listed as "not attempted" with its reason
  (a trigger that did not fire, or a measured bound that puts its effect below the
  gate).

## Correctness invariants

- The C++ book stays bit-identical to the Python reference in `hft/itch.py`. A
  difference is a bug, never a relabeled contract. Seeded parity tests
  (`tests/test_itch_parity.py`) and the real-day parity script
  (`scripts/itch_parity.py`) must pass.
- The bench digest is computed only through the public API (`stats()`, `stock()`,
  `locates()`, `depth()`, `queue()`), so it is independent of the internal layout. The
  50M-prefix digest and the full-day digest (which also hashes the books at every
  10,000,000-message checkpoint) must equal the baseline digests recorded in Task 1
  with the baseline binary. The digest code is frozen after Task 1.
- Parity on the real day at 5,000,000 and 50,000,000 messages: 0 mismatches.
- `validate()` passes in every randomized test after every operation and in the
  replay with `--validate-every 10000000`. Any new structure (level nodes, map
  internals) is covered by `validate()`.
- Peak live orders and peak levels keep their meaning: levels are created and
  emptied at the same points as today.

## Candidates

Provisional order; Task 4 fixes the final order in the plan from the profile before
any of them is coded. Effects are changes of the pass (b) mean ns per message on the
50M in-RAM prefix (negative = faster) and are expectations, not results; thresholds are
median paired speedups.

| # | Candidate | Hypothesis | Expected effect | Keep threshold |
| --- | --- | --- | --- | --- |
| 1 | Lookahead software prefetch | Misses of consecutive messages do not overlap. An optional `prefetch` hook in `parse_binary_file` (`itch.hpp`) running about 16 frames ahead prefetches the map slot of the message's ref (stage 1); about 6 frames ahead it reads the slot and prefetches the pool entry and level (stage 2). Hooks change no state; a prefetch of stale memory is harmless. | -30 to -60% | >= 3%, sign test |
| 2 | Stable level handles | Pooled 32-B level nodes, an 8-B sorted `{price, node}` index per side searched from the back, and `Order.level` (fits the 4 spare bytes of `Order`). Removes the level re-search from every erase and partial reduce; memmoves move 8-B entries (4x less data). Nodes are created and emptied at the same points as levels today, so peaks keep their meaning; `validate()` gains node and index checks. | -10 to -30% | >= 5%, sign test |
| 3 | Locality-preserving map hash | Refs are assigned in increasing order and adds are 45% of messages. A home slot that keeps each aligned group of 16 consecutive refs in one 256-B run turns most add probes into hits on a recently touched line and page. Deletes stay random. `colliding_refs` in the tests uses the new `home_slot`; `OrderMap::validate()` is added. | 0 to -15% (uncertain) | >= 3%, sign test |
| 4 | Huge pages (conditional) | Page walks are a large part of each miss. Attempted only if the zero-code test `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` gave a median speedup of at least 3%. An aligned allocator with `MADV_HUGEPAGE` for the map slots, the order pool and the level nodes. | the tunable test's result | >= 3%, sign test |
| 5 | Single-probe map API | `find_slot`, `erase_at` and `insert_if_absent` remove the second probe of `add` (2 to 1) and one of `replace` (4 to 3). | -1 to -5% | >= 3%, sign test |
| 6 | Hot per-locate header | `check_crossed` after every accepted add or replace reads both sides' best levels (two vectors' back entries). A small per-locate header caching the best bid and ask makes it one read. | -1 to -5% | >= 3%, sign test |
| 7 | Opt-in presizing | Reserving the map, pool and level storage up front removes growth and rehash during the morning ramp. Opt-in, so default memory is unchanged. Task 4's growth counters may bound it below the gate, in which case it is "not attempted". | < 1% | >= 3%, sign test |
| 8 | Header-inlined hot path or LTO | Inlining the book calls into the feed handler removes call overhead and lets the compiler keep values in registers. LTO first; header inlining only if LTO fails its gate. `-ffp-contract=off` must survive: no fused multiply-add in an x86-64-v3 LTO check build (with a positive control that finds them when contraction is allowed), and the engine parity tests pass. | -2 to -10% | >= 3%, sign test |
| 9 | Windowed direct ref index, or smaller `Order`/`Slot` (triggered) | If most lookups are for recent refs, a direct array over the newest 2^22 refs (with the map as fallback for older ones) replaces most hash probes; or smaller entries fit more of the map and pool in cache. | -5 to -20% | windowed index >= 5%; smaller entries >= 3%; sign test |

Pre-registered trigger for candidate 9, evaluated at the start of its task on the code
as it then stands: both

- map plus pool are still at least 20% of pass (b), measured as
  `(median (d) - median (a)) / median (b)` over a 10-pair run of the current build with
  `--passes a,b,d` (pass (d) uses the real `OrderMap` and a pool mirror, with the same
  prefetch if candidate 1 was kept); perf sample shares are reported next to it, but
  perf cannot separate inlined pool code from book code, so the ablation decides; and
- at least 80% of successful ref lookups on the full day have a ref age below 2^22,
  where ref age is the largest ref added so far minus the looked-up ref (from the
  counters build).

If either condition fails, candidate 9 is recorded as "not attempted" with both
values. If both hold, the windowed index is attempted first and the smaller entries
second, each through its own gate.

Rejected before measuring, and recorded as rejected:

- **A `(locate, side, price)` hash of levels.** It adds another random probe into a
  table with hundreds of thousands of entries to every message and still needs an
  ordered structure for the best price and depth. Level handles (candidate 2) remove
  the level lookup from every message that names an existing order without a second
  hash.
- **`-march=native`.** The published binaries, the CI build and the Python wheel must
  stay portable. It would also make fused multiply-add instructions available to the
  floating-point code of the same library, which the `-ffp-contract=off` contract
  exists to keep identical to Python. A speedup that only exists on this laptop's
  instruction set would not describe the shipped code.

## Final confirmation

- The original full-day method, unchanged: the day memory-mapped, 256 MiB windows
  pre-faulted outside the timed spans, `--repeat 3`, `taskset -c 2`. The baseline and
  the final binary are interleaved: base, final, final, base (two processes each,
  six runs of each pass per binary). Reported: every per-run value, the medians and
  the means of passes (a) and (b), pass (c) percentiles and mean overall and for `A`,
  `D`, `U`, `E` and `X`, and pass (c2) (the same with the prefetch hooks issued outside
  the timed region) if prefetch was kept.
- An in-RAM 50M-prefix A/B of the baseline against the final binary with the gate's
  pair count. This deviates from the approved plan, which said 10 pairs: it is the same
  when the gates use 10 pairs and stricter when the A/A test moved them to 20.
- `hftcore_itch_replay` under `/usr/bin/time -v`: maximum RSS below 1 GiB; a replay with
  `--validate-every 10000000` with every validation passing.
- Parity at 5M and 50M messages, and the full-day digest equal to the baseline.
- Warning-free builds and green tests with GCC 13 (Release and ASan/UBSan), GCC 15
  (docker), clang, and the counters build.

The goal verdict uses the same measure as on November 13: the pass (b) mean (and
median) per message of the full-day runs against 120 ns.

## What gets reported (goal met or missed)

A new dated section in `docs/performance-results.md`, next to the unchanged
November 13 section:

- the attribution table from the profile (where the time went before any change);
- the A/A result and the pair count it implied;
- the attempt ledger: every attempt, kept, failed or not attempted, with its numbers;
- the final table: baseline against final on the full day (all values, medians,
  means), pass (c) and (c2) percentiles, the in-RAM A/B, RSS, and the verification
  (digests, parity, validations, builds);
- the goal verdict, met or not met, and if missed the attribution of what remains;
- environment and limitations (WSL2 on a shared laptop, P-core/E-core placement not
  visible, one day, one machine).

Plus a dated experiment row in `docs/project-history.md` (opened as "in progress" when
the profile is recorded, completed with the result), the new flags in `cpp/README.md`,
and this spec's status line updated to the outcome.

## Constraints

- $0 and local only. Raw ITCH data stays in the main checkout's git-ignored
  `data/itch/` and is never committed or published; docs carry only counters, hashes
  and timings. Perf and Cachegrind output stays in the git-ignored scratch directory.
- Builds and runs use CPUs 0-3 only, never 4-5 (the paper bots). Measurements use
  logical CPU 2.
- Nothing is installed into the shared `.venv`; the Python module is built into the
  git-ignored `build/hftcore-py` and used through `PYTHONPATH`.
- Every process stays below 8 GiB RSS (the bench refuses `--in-ram` for spans above
  4 GiB); the final full-day replay stays below 1 GiB.
- No absolute home paths in any file; no `Co-Authored-By` trailers.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| WSL2 noise: P-core/E-core placement, host load, frequency changes | Paired interleaving with seeded order, the A/A floor (and 20 pairs if it is noisy), `calib_ns` per run, the sign test |
| The 50M prefix is morning-heavy and not the whole day | The full-day confirmation with the original method; full-day digests for every kept change |
| Tuning bias (choosing parameters on the runs that decide) | Tuning runs are labeled and never decide; one fresh decision run per candidate |
| The A binary drifting with the source tree | A binaries are built from `git archive` snapshots; `itch_ab.py` prints each binary's SHA-256 |
| Prefetch lookahead reading past the span | The lookahead checks the length prefix and the whole frame against the span before touching a body; ASan tests with exactly sized buffers at span edges |
| Level nodes referenced after the node pool grows | Indices, never pointers, across growth; the deep-book randomized test with `validate()` after every operation |
| A locality hash degrading adversarial ref patterns | The adversarial-ref map tests (Task 2); probe-length counters before and after |
| The digest missing a difference | It hashes every level and FIFO queue at 10M-message checkpoints and the end, plus all counters and stocks; parity at 5M and 50M and the seeded parity tests run as well |
| LTO dropping `-ffp-contract=off` | The shipped build targets baseline x86-64, which has no FMA instructions, so the check uses an extra LTO build for x86-64-v3: no `vfmadd`-family instruction in its binaries, with a positive control (the same sources compiled for x86-64-v3 with `-ffp-contract=fast` do contain them); the engine parity tests pass on the LTO module |
| GCC 15 (CI) rejecting code GCC 13 accepts | Every code task builds in the `gcc:15` container before it is done |
| The goal is still missed | Reported as missed, with the attribution saying what remains |

Optional owner step: run measurement sessions with the laptop plugged in and Windows
set to "best performance" power mode.
