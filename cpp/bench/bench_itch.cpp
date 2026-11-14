// Throughput and per-message latency of the ITCH 5.0 parser and order book on a
// decompressed BinaryFILE trading day (memory-mapped read-only):
//   (a) parse only: every decoded message folds every decoded field into a checksum;
//   (b) parse plus the full order book (a fresh ItchBookBuilder per run);
//   (d) parse plus only the book's order map and pool work (MapPoolVisitor: the real
//       OrderMap, 32-B pool entries, no price levels, FIFO links, prints or symbol filter);
//   (c) per-message latency of one dispatch() call into the builder, timed with rdtscp
//       and recorded in a log-linear histogram (no per-message samples are kept);
//   (c2) the same with the builder's lookahead prefetch hooks (itch::Lookahead: frames
//       itch::kPrefetchFar and kPrefetchNear ahead) issued before each timed region.
// Passes (a), (b) and (d) repeat (--repeat N, default 3) and report each run and the
// median; passes (c) and (c2) run once. Passes (b) and (d) parse with the prefetch hooks
// (their visitors define them); pass (a) does not. Output is aggregates only: no
// per-order or per-stock data.
// Attribution: (b) - (d) is the price levels, FIFO links and the feed handler; (d) - (a)
// is the map and pool, slightly understated because (a) also folds every decoded field
// into its checksum and (d) does not.
//
// Run it pinned to ONE core (`taskset -c N hftcore_bench_itch FILE`): rdtscp readings from
// different cores are not comparable. Pass (c) counts CPU-id changes and prints the count.
//
// The file may be larger than the page cache, so input I/O is kept out of the timings:
// the mapping is consumed in 256 MiB windows; each window is pre-faulted (one byte per
// page touched) before the clock starts and released (MADV_DONTNEED) after it. The
// headline rate is CPU-bound (the sum of the timed spans); end-to-end wall time including
// page-in is printed next to it, with page-fault counts for the timed spans and for the
// untimed page-in. A non-zero major-fault count inside a timed span means the input was
// evicted between page-in and use: do not publish that run as parser cost.
//
// The checksum folds every decoded field (header, numbers, characters and the symbol,
// subtype, reason, MPID and attribution texts); no decoded field is left unread.
//
//   hftcore_bench_itch FILE [--passes LIST] [--repeat N] [--prefix-messages N] [--in-ram]
//                           [--digest] [--digest-every N] [--cg-start N --cg-count M]
//   hftcore_bench_itch --mem-probe
//
// --passes picks a subset of a,b,d,c,c2 (or none); passes always run in the order a, b, d,
// c, c2.
// --prefix-messages N uses only the first N frames (the end-of-session marker counts as a
// frame). --in-ram copies that span into anonymous memory first, so no pass touches the
// file mapping or the pager. Every walk over the mapping (frame count, prefix cut, digest)
// uses the same windowed pager as the passes, so the resident file pages stay at about
// one window. Besides the human-readable lines, the bench prints machine lines: BENCH
// (the input), RESULT (one per run of a timed pass, and per type for passes (c) and (c2)),
// SELFCHECK (c_matches_b and validate cover pass (c2) as well)
// and, with --digest, DIGEST: an untimed FNV-1a hash of every counter, stock and FIFO
// queue, read through the builder's public API at every --digest-every frames (default
// 10,000,000) and at the end. --cg-start N --cg-count M wrap the M frames after the first N
// of pass (b) in Cachegrind's instrumentation markers. --mem-probe times a pointer chase over
// buffer sizes from 32 KiB to 512 MiB with 4 KiB and with 2 MiB pages.
// Built with HFTCORE_BOOK_STATS (CMake -DHFTCORE_BOOK_STATS=ON; slower, never for timings),
// the book's counters of pass (b)'s last run follow that run as BOOK_STATS lines:
//   BOOK_STATS <name> count=<n> sum=<n> max=<n> log2=<k>:<count>,...  (nonzero buckets only)
//   BOOK_STATS map_grow grows=<n> slots_rehashed=<n>
//   BOOK_STATS pool_growth appended=<n> reallocations=<n> bytes_copied=<n>
// Exit status: 0 when every self-check holds, 1 when one fails, 2 for usage or input errors.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <x86intrin.h>
#endif

#if __has_include(<valgrind/cachegrind.h>)
#include <valgrind/cachegrind.h>
#define HFT_BENCH_CACHEGRIND 1
#else
#define HFT_BENCH_CACHEGRIND 0
#endif

#include "hftcore/itch.hpp"
#include "hftcore/itch_book.hpp"

using namespace hftcore;
using Clock = std::chrono::steady_clock;
using ull = unsigned long long;

namespace {

constexpr std::size_t kWindow = std::size_t{256} << 20;
constexpr std::size_t kPage = 4096;
constexpr std::size_t kLead = std::size_t{1} << 20;  // pass (c) refills when this close to the end

[[noreturn]] void fail(const char* what, const char* detail = "") {
  std::fprintf(stderr, "bench_itch: %s%s%s\n", what, *detail ? ": " : "", detail);
  std::exit(2);
}

// --- clock calibration kernel -------------------------------------------------------------

volatile std::uint64_t calib_sink = 0;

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

// --- timer ------------------------------------------------------------------

#if defined(__x86_64__)
constexpr bool kTsc = true;
inline std::uint64_t tick_begin(unsigned& cpu) {
  _mm_lfence();  // earlier loads complete before the clock is read
  const std::uint64_t t = __rdtscp(&cpu);
  _mm_lfence();  // the timed region does not start before the clock is read
  return t;
}
inline std::uint64_t tick_end(unsigned& cpu) {
  const std::uint64_t t = __rdtscp(&cpu);  // waits for the timed region to finish
  _mm_lfence();
  return t;
}
#else
constexpr bool kTsc = false;
inline std::uint64_t tick_now() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
          .count());
}
inline std::uint64_t tick_begin(unsigned& cpu) {
  cpu = 0;
  return tick_now();
}
inline std::uint64_t tick_end(unsigned& cpu) {
  cpu = 0;
  return tick_now();
}
#endif

// Ticks per nanosecond, calibrated against steady_clock over at least 200 ms.
double calibrate_ticks_per_ns() {
  if (!kTsc) return 1.0;
  unsigned cpu;
  const auto c0 = Clock::now();
  const std::uint64_t t0 = tick_begin(cpu);
  while (Clock::now() - c0 < std::chrono::milliseconds(250)) {
  }
  const std::uint64_t t1 = tick_end(cpu);
  const auto c1 = Clock::now();
  const double ns =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(c1 - c0).count());
  return static_cast<double>(t1 - t0) / ns;
}

// Median cost, in ticks, of an empty begin/end pair (the timer's own overhead).
std::uint64_t calibrate_overhead_ticks() {
  constexpr std::size_t kRuns = 1'000'000;
  std::vector<std::uint32_t> v(kRuns);
  unsigned cpu;
  for (auto& x : v) {
    const std::uint64_t a = tick_begin(cpu);
    const std::uint64_t b = tick_end(cpu);
    x = static_cast<std::uint32_t>(std::min<std::uint64_t>(b - a, 0xffffffffu));
  }
  std::nth_element(v.begin(), v.begin() + kRuns / 2, v.end());
  return v[kRuns / 2];
}

// --- log-linear histogram -----------------------------------------------------

// Values below 2^kSubBits are exact; above, each power of two is split into 2^kSubBits
// equal buckets, so a bucket is at most 1/64 (1.6%) of its lower bound wide and a
// reported percentile (the bucket midpoint, never above the recorded maximum) is within
// 0.8% of the recorded value.
class Histogram {
 public:
  static constexpr int kSubBits = 6;
  static constexpr std::size_t kSub = std::size_t{1} << kSubBits;

  void record(std::uint64_t v) {
    ++counts_[index(v)];
    ++n_;
    sum_ += v;
    max_ = std::max(max_, v);
  }
  std::uint64_t count() const { return n_; }
  std::uint64_t max() const { return max_; }
  // Exact mean of the recorded values (a running sum, not bucket midpoints).
  double mean() const { return n_ ? static_cast<double>(sum_) / static_cast<double>(n_) : 0.0; }

  // Value (ticks) at percentile p in [0, 100]: nearest rank, bucket midpoint, <= max.
  double percentile(double p) const {
    if (n_ == 0) return 0;
    const auto rank = std::max<std::uint64_t>(
        1, static_cast<std::uint64_t>(std::ceil(p / 100.0 * static_cast<double>(n_))));
    std::uint64_t seen = 0;
    for (std::size_t i = 0; i < counts_.size(); ++i) {
      seen += counts_[i];
      if (seen >= rank) {
        const auto [lo, width] = bucket(i);
        const double mid = static_cast<double>(lo) + static_cast<double>(width - 1) / 2.0;
        return std::min(mid, static_cast<double>(max_));
      }
    }
    return static_cast<double>(max_);
  }

 private:
  static std::size_t index(std::uint64_t v) {
    if (v < kSub) return static_cast<std::size_t>(v);
    const int shift = std::bit_width(v) - 1 - kSubBits;
    return (static_cast<std::size_t>(shift) + 1) * kSub + ((v >> shift) - kSub);
  }
  // Lower bound and width of bucket i.
  static std::pair<std::uint64_t, std::uint64_t> bucket(std::size_t i) {
    if (i < kSub) return {i, 1};
    const std::size_t shift = i / kSub - 1;
    return {(std::uint64_t{kSub} + i % kSub) << shift, std::uint64_t{1} << shift};
  }

  std::array<std::uint64_t, (64 - kSubBits + 1) * kSub> counts_{};
  std::uint64_t n_ = 0, sum_ = 0, max_ = 0;
};

// --- parse-only visitor ---------------------------------------------------------

// Every message field that any struct in itch.hpp declares. The visitor folds whichever
// of them the message has, so a message's whole decoded payload feeds the checksum and
// the compiler cannot drop any of the decoding.
#define ITCH_FIELDS(X)                                                                          \
  X(ref) X(new_ref) X(match) X(shares) X(price) X(side) X(stock) X(attribution) X(printable)    \
  X(event_code) X(market_category) X(financial_status) X(round_lot_size) X(round_lots_only)     \
  X(issue_classification) X(issue_subtype) X(authenticity) X(short_sale_threshold) X(ipo_flag)  \
  X(luld_tier) X(etp_flag) X(etp_leverage) X(inverse) X(state) X(reserved) X(reason) X(action)  \
  X(mpid) X(primary) X(mode) X(level1) X(level2) X(level3) X(level) X(release_time)             \
  X(release_qualifier) X(reference) X(upper) X(lower) X(extension) X(market_code)               \
  X(cross_type) X(paired) X(imbalance) X(direction) X(far_price) X(near_price)                  \
  X(price_variation) X(interest) X(open_eligibility) X(min_price) X(max_price) X(near_time)     \
  X(lower_collar) X(upper_collar)

struct ChecksumVisitor {
  std::uint64_t sum = 0;

  void fold(std::uint64_t x) { sum = std::rotl(sum, 7) ^ (x + 0x9e3779b97f4a7c15ULL); }

  template <class T>
  void field(const T& v) {
    if constexpr (std::is_integral_v<T>) {
      fold(static_cast<std::uint64_t>(static_cast<std::make_unsigned_t<T>>(v)));
    } else {  // std::array<char, N>, N <= 8
      std::uint64_t packed = 0;
      std::memcpy(&packed, v.data(), v.size());
      fold(packed);
    }
  }

  template <class M>
  void operator()(const M& m) {
    fold(m.h.timestamp ^ (std::uint64_t{m.h.locate} << 48) ^ (std::uint64_t{m.h.tracking} << 32) ^
         static_cast<unsigned char>(m.h.type));
#define ITCH_FOLD(name) \
  if constexpr (requires { m.name; }) field(m.name);
    ITCH_FIELDS(ITCH_FOLD)
#undef ITCH_FOLD
  }
};

// --- file, paging and process helpers --------------------------------------------------

struct Mapping {
  const std::uint8_t* data = nullptr;
  std::size_t size = 0;
};

// Maps the file read-only; the descriptor stays open for the --in-ram copy (pread).
Mapping map_file(const char* path, int& fd) {
  fd = ::open(path, O_RDONLY);
  if (fd < 0) fail("cannot open", path);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) fail("empty or unreadable file", path);
  void* p = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) fail("mmap failed", path);
  ::madvise(p, static_cast<std::size_t>(st.st_size), MADV_SEQUENTIAL);
  return {static_cast<const std::uint8_t*>(p), static_cast<std::size_t>(st.st_size)};
}

// Copies the first `bytes` of the file into a private anonymous mapping (4 KiB pages)
// with pread in 64 MiB pieces, so every page is touched before any pass runs. The file
// mapping is not read, so it stays non-resident.
Mapping copy_to_ram(int fd, std::size_t bytes, const char* path) {
  void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) fail("cannot allocate the --in-ram buffer");
  ::madvise(p, bytes, MADV_NOHUGEPAGE);
  auto* dst = static_cast<std::uint8_t*>(p);
  constexpr std::size_t kPiece = std::size_t{64} << 20;
  for (std::size_t off = 0; off < bytes;) {
    const ssize_t got =
        ::pread(fd, dst + off, std::min(kPiece, bytes - off), static_cast<off_t>(off));
    if (got <= 0) fail("read failed", path);
    off += static_cast<std::size_t>(got);
  }
  return {dst, bytes};
}

struct Faults {
  long major = 0, minor = 0;
  Faults operator-(const Faults& o) const { return {major - o.major, minor - o.minor}; }
  Faults& operator+=(const Faults& o) {
    major += o.major;
    minor += o.minor;
    return *this;
  }
};

Faults faults_now() {
  rusage ru{};
  ::getrusage(RUSAGE_SELF, &ru);
  return {ru.ru_majflt, ru.ru_minflt};
}

// Pre-faults the mapping ahead of the parser (one byte per page) and releases what the
// parser has finished with, so the working set stays at about one window and no page-in
// happens inside a timed span. Page-in faults are tallied separately. An inactive pager
// (input copied into RAM) does nothing at all: MADV_DONTNEED on anonymous memory would
// zero the input.
class Pager {
 public:
  Pager(const Mapping& m, bool active) : m_(m), active_(active) {}

  // Makes [pos, pos + bytes) resident (clamped to the file).
  void prepare(std::size_t pos, std::size_t bytes) {
    if (!active_) return;
    const std::size_t hi = std::min(m_.size, pos + bytes);
    const std::size_t lo = std::max(touched_, pos) & ~(kPage - 1);
    if (hi <= lo) return;
    const Faults before = faults_now();
    volatile std::uint8_t sink = 0;
    std::uint8_t acc = 0;
    for (std::size_t p = lo; p < hi; p += kPage) acc = static_cast<std::uint8_t>(acc + m_.data[p]);
    acc = static_cast<std::uint8_t>(acc + m_.data[hi - 1]);
    sink = acc;
    (void)sink;
    touched_ = hi;
    paged_ += faults_now() - before;
  }
  // Drops the page mappings below pos (the page cache keeps the data).
  void release_before(std::size_t pos) {
    if (!active_) return;
    const std::size_t hi = pos & ~(kPage - 1);
    if (hi > released_) {
      ::madvise(const_cast<std::uint8_t*>(m_.data) + released_, hi - released_, MADV_DONTNEED);
      released_ = hi;
    }
  }
  // End of the resident prefix; all of it for an inactive pager (nothing to page in).
  std::size_t touched() const { return active_ ? touched_ : m_.size; }
  const Faults& paged() const { return paged_; }

 private:
  const Mapping& m_;
  bool active_;
  std::size_t touched_ = 0, released_ = 0;
  Faults paged_;
};

// Position in a walk over whole frames (2-byte length prefix, then the body).
struct Walk {
  std::size_t pos = 0;
  std::uint64_t frames = 0;    // frames passed, the end-of-session marker included
  std::uint64_t messages = 0;  // frames with a body (length > 0)
  bool ended = false;          // the end-of-session marker was passed

  // Steps over complete frames that end by hi until `target` frames have been passed,
  // the end-of-session marker has been passed, or the next frame does not end by hi.
  void step(const std::uint8_t* data, std::size_t hi, std::uint64_t target) {
    while (frames < target && !ended && hi - pos >= 2) {
      const std::size_t length = itch::load_be16(data + pos);
      if (length == 0) {
        pos += 2;
        ++frames;
        ended = true;
        break;
      }
      if (hi - pos - 2 < length) break;
      pos += 2 + length;
      ++frames;
      ++messages;
    }
  }
};

// Advances w window by window until `target` frames have been passed (or no complete
// frame is left), paging the input in ahead and releasing it behind. on_piece(from, to)
// sees each stretch of whole frames while it is still resident.
template <class OnPiece>
void advance(const Mapping& m, Pager& pager, Walk& w, std::uint64_t target, OnPiece&& on_piece) {
  while (w.frames < target && !w.ended) {
    pager.prepare(w.pos, kWindow);
    const std::size_t from = w.pos;
    w.step(m.data, std::min(m.size, from + kWindow), target);
    if (w.pos == from) break;  // only an incomplete frame (or nothing) is left
    on_piece(from, w.pos);
    pager.release_before(w.pos);
  }
}

// Walks the first `target` frames of m (all complete frames for UINT64_MAX).
Walk walk_frames(const Mapping& m, bool paged, std::uint64_t target) {
  Pager pager(m, paged);
  Walk w;
  advance(m, pager, w, target, [](std::size_t, std::size_t) {});
  pager.release_before(m.size);
  return w;
}

// AnonHugePages of the process in KiB (0 when /proc does not report it).
unsigned long long anon_huge_kib() {
  std::FILE* f = std::fopen("/proc/self/smaps_rollup", "r");
  if (!f) return 0;
  char line[256];
  unsigned long long kib = 0;
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, "AnonHugePages:", 14) == 0) {
      kib = std::strtoull(line + 14, nullptr, 10);
      break;
    }
  }
  std::fclose(f);
  return kib;
}

// Resident anonymous memory (the books, not the mapped file) in MiB from /proc.
double rss_anon_mib() {
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0;
  char line[256];
  double kib = 0;
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, "RssAnon:", 8) == 0) {
      kib = std::strtod(line + 8, nullptr);
      break;
    }
  }
  std::fclose(f);
  return kib / 1024.0;
}

double peak_rss_mib() {
  rusage ru{};
  ::getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / 1024.0;  // Linux reports KiB
}

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// --- passes (a) and (b) -------------------------------------------------------------------

struct PassResult {
  double cpu_seconds = 0;   // sum of the timed spans (parse/book work only)
  double wall_seconds = 0;  // end to end, including page-in, release and RSS sampling
  std::size_t left = 0;     // bytes of an incomplete frame at the end of the file
  Faults timed;             // faults inside timed spans
  Faults paged;             // faults while paging the input in (untimed)
};

// Parses the input window by window. Only parse_binary_file is inside a timed span.
// `cuts` are ascending frame boundaries: no window crosses one, and on_cut(i) runs
// (untimed) when the parser reaches cuts[i].
template <class Visitor, class OnCut>
PassResult run_pass(const Mapping& m, bool paged, Visitor& visitor, itch::ReadStats& stats,
                    double& peak_anon, std::span<const std::size_t> cuts, OnCut&& on_cut) {
  PassResult r;
  Pager pager(m, paged);
  const auto wall0 = Clock::now();
  std::size_t pos = 0, next_cut = 0;
  while (pos < m.size) {
    while (next_cut < cuts.size() && cuts[next_cut] <= pos) on_cut(next_cut++);
    pager.prepare(pos, kWindow);  // untimed page-in
    std::size_t len = std::min(kWindow, m.size - pos);
    if (next_cut < cuts.size()) len = std::min(len, cuts[next_cut] - pos);
    const Faults f0 = faults_now();
    const auto t0 = Clock::now();
    const std::size_t used = itch::parse_binary_file({m.data + pos, len}, visitor, stats);
    r.cpu_seconds += seconds_since(t0);
    r.timed += faults_now() - f0;
    if (used == 0) break;  // incomplete frame at the end of the file: nothing more to parse
    pos += used;
    pager.release_before(pos);
    peak_anon = std::max(peak_anon, rss_anon_mib());  // outside the timed span
  }
  while (next_cut < cuts.size()) on_cut(next_cut++);
  pager.release_before(m.size);
  r.left = m.size - pos;
  r.paged = pager.paged();
  r.wall_seconds = seconds_since(wall0);
  return r;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

void print_run(std::size_t k, std::uint64_t messages, const PassResult& r) {
  const double n = static_cast<double>(messages);
  std::printf("  run %2zu  cpu-bound %8.3f s  %7.1f ns/msg  %7.2f Mmsg/s | end-to-end %8.3f s "
              "(incl. page-in)\n",
              k, r.cpu_seconds, r.cpu_seconds * 1e9 / n, n / r.cpu_seconds / 1e6, r.wall_seconds);
  std::printf("          faults in timed spans: major=%ld minor=%ld (minor includes the book's own "
              "memory growth) | page-in (untimed): major=%ld minor=%ld\n",
              r.timed.major, r.timed.minor, r.paged.major, r.paged.minor);
}

void print_median(std::uint64_t messages, const std::vector<PassResult>& runs) {
  std::vector<double> cpu, wall;
  for (const PassResult& r : runs) {
    cpu.push_back(r.cpu_seconds);
    wall.push_back(r.wall_seconds);
  }
  const double c = median(cpu), n = static_cast<double>(messages);
  std::printf("  median  cpu-bound %8.3f s  %7.1f ns/msg  %7.2f Mmsg/s | end-to-end %8.3f s\n", c,
              c * 1e9 / n, n / c / 1e6, median(wall));
  long major = 0;
  for (const PassResult& r : runs) major += r.timed.major;
  if (major > 0) {
    std::printf("  WARNING: %ld major page fault(s) inside timed spans: input was evicted after "
                "page-in; these timings include disk reads\n",
                major);
  }
}

// --- pass (d): map and pool only -----------------------------------------------------------

// The book's order map and pool work with no price levels, FIFO links, prints or symbol
// filter: the real OrderMap (so map changes reach this pass too), 32-B pool entries laid
// out like OrderBook::Order with a LIFO free list, and the book's accept and reject rules,
// so its live and peak live counts must equal the book's. It has the book's map and pool
// prefetch hooks, so the parse prefetches for it as it does for the builder.
class MapPoolVisitor {
 public:
  void operator()(const itch::AddOrder& m) {
    if (m.shares == 0 || (m.side != 'B' && m.side != 'S')) return;
    if (map_.find(m.ref) != kNone) return;  // duplicate ref
    insert(m.ref, m.h.locate, m.side, m.shares, m.price);
  }
  void operator()(const itch::OrderExecuted& m) { reduce(m.ref, m.shares); }
  void operator()(const itch::OrderExecutedWithPrice& m) { reduce(m.ref, m.shares); }
  void operator()(const itch::OrderCancel& m) { reduce(m.ref, m.shares); }
  void operator()(const itch::OrderDelete& m) {
    const std::uint32_t index = map_.find(m.ref);
    if (index != kNone) erase(m.ref, index);
  }
  void operator()(const itch::OrderReplace& m) {
    const std::uint32_t index = map_.find(m.ref);
    if (index == kNone || m.shares == 0) return;
    if (m.new_ref != m.ref && map_.find(m.new_ref) != kNone) return;  // duplicate new ref
    const std::uint16_t locate = pool_[index].locate;
    const char side = pool_[index].side;
    erase(m.ref, index);
    insert(m.new_ref, locate, side, m.shares, m.price);
  }

  // The builder's prefetch hooks without the levels: far, the map slots of the frame's
  // refs; near, the pool entry of the order an E, C, X, D or U names.
  void prefetch_far(const std::uint8_t* body, std::size_t length) const {
    const char type = static_cast<char>(body[0]);
    if (length != itch::message_length(type)) return;
    switch (type) {
      case 'U':
        map_.prefetch(itch::load_be64(body + kRefAt + 8));
        [[fallthrough]];
      case 'A':
      case 'F':
      case 'E':
      case 'C':
      case 'X':
      case 'D':
        map_.prefetch(itch::load_be64(body + kRefAt));
        break;
      default:
        break;
    }
  }
  void prefetch_near(const std::uint8_t* body, std::size_t length) const {
    const char type = static_cast<char>(body[0]);
    if (length != itch::message_length(type)) return;
    switch (type) {
      case 'E':
      case 'C':
      case 'X':
      case 'D':
      case 'U': {
        const std::uint32_t index = map_.peek(itch::load_be64(body + kRefAt));
        if (index != kNone) __builtin_prefetch(pool_.data() + index);
        break;
      }
      default:
        break;
    }
  }

  std::size_t live() const { return live_; }
  std::size_t peak_live() const { return peak_live_; }

 private:
  static constexpr std::uint32_t kNone = OrderMap::kNone;
  static constexpr std::size_t kRefAt = 11;  // offset of the ref in an order message body
  struct Entry {  // the layout of OrderBook::Order
    std::uint64_t ref;
    std::uint32_t shares;
    std::uint32_t price;
    std::uint16_t locate;
    char side;
    std::uint32_t prev;
    std::uint32_t next;  // free-list link of a free entry
  };
  static_assert(sizeof(Entry) == 32);

  void insert(std::uint64_t ref, std::uint16_t locate, char side, std::uint32_t shares,
              std::uint32_t price) {
    std::uint32_t index;
    if (free_head_ != kNone) {
      index = free_head_;
      free_head_ = pool_[index].next;
    } else {
      index = static_cast<std::uint32_t>(pool_.size());
      pool_.emplace_back();
    }
    map_.insert(ref, index);
    pool_[index] = {ref, shares, price, locate, side, kNone, kNone};
    if (++live_ > peak_live_) peak_live_ = live_;
  }
  void erase(std::uint64_t ref, std::uint32_t index) {
    map_.erase(ref);
    pool_[index].next = free_head_;
    free_head_ = index;
    --live_;
  }
  // E, C and X: the shares come off the order, which leaves when none are left.
  void reduce(std::uint64_t ref, std::uint32_t shares) {
    const std::uint32_t index = map_.find(ref);
    if (index == kNone) return;
    Entry& e = pool_[index];
    e.shares = shares < e.shares ? e.shares - shares : 0;
    if (e.shares == 0) erase(ref, index);
  }

  OrderMap map_;
  std::vector<Entry> pool_;
  std::uint32_t free_head_ = kNone;
  std::size_t live_ = 0, peak_live_ = 0;
};

// --- pass (c): per-message latency ------------------------------------------------------

struct Latency {
  Histogram all;
  std::array<Histogram, 5> by_type;  // A D U E X
  static constexpr std::array<char, 5> kTypes = {'A', 'D', 'U', 'E', 'X'};
};

void print_latency(const char* name, const Histogram& h, double ns_per_tick) {
  if (h.count() == 0) {
    std::printf("  %-8s n=0\n", name);
    return;
  }
  std::printf("  %-8s n=%-11llu mean=%8.1f ns  p50=%8.1f ns  p99=%8.1f ns  p99.9=%9.1f ns  "
              "max=%11.1f ns\n",
              name, static_cast<ull>(h.count()), h.mean() * ns_per_tick,
              h.percentile(50) * ns_per_tick, h.percentile(99) * ns_per_tick,
              h.percentile(99.9) * ns_per_tick, static_cast<double>(h.max()) * ns_per_tick);
}

// Machine line for one run of pass (a) or (b): ns_per_msg is the CPU-bound rate.
void print_result(char pass, std::size_t run, std::uint64_t messages, const PassResult& r,
                  double calib, const char* input) {
  std::printf("RESULT pass=%c run=%zu messages=%llu ns_per_msg=%.3f cpu_s=%.6f wall_s=%.6f "
              "major_faults=%ld minor_faults=%ld calib_ns=%.4f anon_huge_kib=%llu input=%s\n",
              pass, run, static_cast<ull>(messages),
              r.cpu_seconds * 1e9 / static_cast<double>(messages), r.cpu_seconds, r.wall_seconds,
              r.timed.major, r.timed.minor, calib, anon_huge_kib(), input);
}

// Machine line for one row of pass (c) or (c2).
void print_latency_result(const char* pass, const char* type, const Histogram& h,
                          double ns_per_tick, double overhead_ns, double calib,
                          unsigned long long huge, const char* input) {
  std::printf("RESULT pass=%s run=1 type=%s n=%llu mean_ns=%.1f p50_ns=%.1f p99_ns=%.1f "
              "p999_ns=%.1f max_ns=%.1f overhead_ns=%.1f calib_ns=%.4f anon_huge_kib=%llu "
              "input=%s\n",
              pass, type, static_cast<ull>(h.count()), h.mean() * ns_per_tick,
              h.percentile(50) * ns_per_tick, h.percentile(99) * ns_per_tick,
              h.percentile(99.9) * ns_per_tick, static_cast<double>(h.max()) * ns_per_tick,
              overhead_ns, calib, huge, input);
}

// Outcome of one hand-driven latency walk: the builder's counters and validate() verdict.
struct LatencyRun {
  ItchStats stats;
  std::string verdict;
};

// Pass (c), or with Prefetch pass (c2): walks the frames by hand and times each dispatch()
// into a fresh builder. Pass (c2) first calls the builder's prefetch hooks for the frames
// itch::kPrefetchFar and kPrefetchNear ahead (itch::Lookahead, as parse_binary_file
// does), outside the timed region.
template <bool Prefetch>
LatencyRun run_latency(const Mapping& input, bool paged, double& peak_anon,
                       const char* input_name) {
  const char* pass = Prefetch ? "c2" : "c";
  const double ticks_per_ns = calibrate_ticks_per_ns();
  const std::uint64_t overhead = calibrate_overhead_ticks();
  const double ns_per_tick = 1.0 / ticks_per_ns;
  if (Prefetch) {
    std::printf("\n(c2) per-message latency with prefetch: one dispatch() call into the builder, "
                "after its hooks for the frames %zu and %zu ahead (outside the timed region)\n",
                itch::kPrefetchFar, itch::kPrefetchNear);
  } else {
    std::printf("\n(c) per-message latency: one dispatch() call into the builder\n");
  }
  std::printf("  timer: %s, %.4f ticks/ns (%.3f GHz), overhead %llu ticks = %.1f ns "
              "(median of 1,000,000 empty regions, subtracted, clamped at 0)\n",
              kTsc ? "rdtscp after lfence" : "steady_clock", ticks_per_ns, ticks_per_ns,
              static_cast<ull>(overhead), static_cast<double>(overhead) * ns_per_tick);
  std::printf("  histogram: log-linear, %zu buckets per power of two; percentiles are bucket "
              "midpoints, within 0.8%% of the recorded value (max is exact); the mean is "
              "exact\n",
              Histogram::kSub);

  auto latency = std::make_unique<Latency>();
  std::array<Histogram*, 256> route{};
  for (std::size_t i = 0; i < Latency::kTypes.size(); ++i) {
    route[static_cast<unsigned char>(Latency::kTypes[i])] = &latency->by_type[i];
  }
  auto builder = std::make_unique<ItchBookBuilder>();
  itch::ReadStats& rs = builder->read_stats();
  Pager pager(input, paged);
  // Pass (c2)'s hooks see the same frames the walk dispatches (the lookahead stays within
  // kPrefetchFar frames of the walk, far inside the kLead bytes paged in ahead; the first
  // window is paged in before the lookahead reads its first frames).
  pager.prepare(0, kWindow);
  itch::Lookahead ahead({input.data, input.size});
  std::size_t frame = 0;
  const double calib = calib_ns();
  const Faults pass_faults0 = faults_now();
  volatile std::uint8_t body_sink = 0;
  unsigned cpu_begin = 0, cpu_end = 0, last_cpu = ~0u;
  std::uint64_t cpu_changes = 0;
  std::size_t pos = 0;
  while (pos + 2 <= input.size && !rs.end_of_session) {
    if (pos + kLead > pager.touched() && pager.touched() < input.size) {
      pager.prepare(pos, kWindow);  // page-in between messages, never inside a timed region
      pager.release_before(pos);
      peak_anon = std::max(peak_anon, rss_anon_mib());
    }
    const std::size_t length = itch::load_be16(input.data + pos);
    if (length == 0) {
      rs.end_of_session = true;
      pos += 2;
      rs.trailing_bytes += input.size - pos;
      pos = input.size;
      break;
    }
    if (input.size - pos - 2 < length) break;  // incomplete frame at the end of the input
    const std::uint8_t* body = input.data + pos + 2;
    body_sink = body[length - 1];  // the whole body is resident before the clock starts
    if constexpr (Prefetch) ahead.before(frame, *builder);
    ++frame;
    ++rs.messages;
    ++rs.by_type[body[0]];
    const std::uint64_t t0 = tick_begin(cpu_begin);
    const itch::FrameResult result = itch::dispatch(body, length, *builder);
    const std::uint64_t t1 = tick_end(cpu_end);
    switch (result) {
      case itch::FrameResult::Ok:
        break;
      case itch::FrameResult::Unknown:
        ++rs.unknown_types;
        break;
      case itch::FrameResult::Malformed:
        ++rs.malformed;
        break;
    }
    if (cpu_begin != last_cpu || cpu_end != cpu_begin) ++cpu_changes;
    last_cpu = cpu_end;
    const std::uint64_t raw = t1 - t0;
    const std::uint64_t ticks = raw > overhead ? raw - overhead : 0;
    latency->all.record(ticks);
    if (Histogram* h = route[body[0]]) h->record(ticks);
    pos += 2 + length;
    if ((rs.messages & 0xfffff) == 0) peak_anon = std::max(peak_anon, rss_anon_mib());
  }
  (void)body_sink;
  pager.release_before(input.size);
  peak_anon = std::max(peak_anon, rss_anon_mib());
  const unsigned long long huge = anon_huge_kib();  // the builder is still alive
  const Faults pass_faults = faults_now() - pass_faults0;
  LatencyRun run;
  run.stats = builder->stats();
  run.stats.truncated_bytes = pos < input.size ? input.size - pos : 0;
  print_latency("all", latency->all, ns_per_tick);
  for (std::size_t i = 0; i < Latency::kTypes.size(); ++i) {
    const char name[2] = {Latency::kTypes[i], 0};
    print_latency(name, latency->by_type[i], ns_per_tick);
  }
  // The first change is the first reading; more means the process moved between CPUs.
  std::printf("  CPU-id changes seen by rdtscp: %llu (1 = pinned to one core; more means the "
              "timings mix cores)\n",
              static_cast<ull>(cpu_changes));
  std::printf("  page faults, whole pass: major=%ld minor=%ld; of which input page-in (outside "
              "timed regions): major=%ld minor=%ld. Remaining faults are the book's and "
              "histograms' own memory growth; remaining MAJOR faults would mean input pages "
              "were evicted after page-in\n",
              pass_faults.major, pass_faults.minor, pager.paged().major, pager.paged().minor);
  run.verdict = builder->book().validate();
  std::printf("  book validate after pass (%s): %s\n", pass,
              run.verdict.empty() ? "ok" : run.verdict.c_str());
  const double overhead_ns = static_cast<double>(overhead) * ns_per_tick;
  print_latency_result(pass, "all", latency->all, ns_per_tick, overhead_ns, calib, huge,
                       input_name);
  for (std::size_t i = 0; i < Latency::kTypes.size(); ++i) {
    const char name[2] = {Latency::kTypes[i], 0};
    print_latency_result(pass, name, latency->by_type[i], ns_per_tick, overhead_ns, calib, huge,
                         input_name);
  }
  return run;
}

#if HFTCORE_BOOK_STATS
// BOOK_STATS lines for the book's counters (bucket k of a histogram: [2^(k-1), 2^k), k >= 1).
void print_book_stats(const BookStats& s) {
  const std::pair<const char*, const Log2Histogram*> histograms[] = {
      {"level_search_insert", &s.level_search_insert},
      {"level_search_erase", &s.level_search_erase},
      {"level_search_reduce", &s.level_search_reduce},
      {"level_insert_from_back", &s.level_insert_from_back},
      {"level_erase_from_back", &s.level_erase_from_back},
      {"level_memmove_bytes", &s.level_memmove_bytes},
      {"map_probe_find", &s.map_probe_find},
      {"map_probe_insert", &s.map_probe_insert},
      {"map_probe_erase", &s.map_probe_erase},
      {"map_shift_erase", &s.map_shift_erase},
      {"ref_age_find", &s.ref_age_find},
      {"free_reuse_age", &s.free_reuse_age},
  };
  for (const auto& [name, h] : histograms) {
    std::printf("BOOK_STATS %s count=%llu sum=%llu max=%llu log2=", name,
                static_cast<ull>(h->count), static_cast<ull>(h->sum), static_cast<ull>(h->max));
    const char* sep = "";
    for (std::size_t k = 0; k < h->buckets.size(); ++k) {
      if (h->buckets[k] == 0) continue;
      std::printf("%s%zu:%llu", sep, k, static_cast<ull>(h->buckets[k]));
      sep = ",";
    }
    std::printf("\n");
  }
  std::printf("BOOK_STATS map_grow grows=%llu slots_rehashed=%llu\n",
              static_cast<ull>(s.map_grow.grows), static_cast<ull>(s.map_grow.slots_rehashed));
  std::printf("BOOK_STATS pool_growth appended=%llu reallocations=%llu bytes_copied=%llu\n",
              static_cast<ull>(s.pool_growth.appended),
              static_cast<ull>(s.pool_growth.reallocations),
              static_cast<ull>(s.pool_growth.bytes_copied));
}
#endif

bool same_read(const itch::ReadStats& a, const itch::ReadStats& b) {
  return a.messages == b.messages && a.by_type == b.by_type && a.unknown_types == b.unknown_types &&
         a.malformed == b.malformed && a.trailing_bytes == b.trailing_bytes &&
         a.end_of_session == b.end_of_session;
}

bool same_stats(const ItchStats& a, const ItchStats& b) {
  return same_read(a.read, b.read) && a.truncated_bytes == b.truncated_bytes &&
         a.unknown_refs == b.unknown_refs && a.duplicate_refs == b.duplicate_refs &&
         a.overfills == b.overfills && a.invalid == b.invalid && a.crossed == b.crossed &&
         a.filtered == b.filtered && a.live_orders == b.live_orders &&
         a.peak_live_orders == b.peak_live_orders && a.levels == b.levels &&
         a.peak_levels == b.peak_levels;
}

// --- digest (frozen: later tasks compare against the hashes it gives) ----------------------

// 64-bit FNV-1a, one byte at a time; integers are appended little-endian at their width.
class Fnv1a {
 public:
  void byte(std::uint8_t b) {
    h_ ^= b;
    h_ *= 0x100000001b3ULL;
  }
  template <class T>
  void le(T v) {
    static_assert(std::is_unsigned_v<T>);
    for (std::size_t i = 0; i < sizeof(T); ++i) byte(static_cast<std::uint8_t>(v >> (8 * i)));
  }
  void u8(std::uint8_t v) { le(v); }
  void u16(std::uint16_t v) { le(v); }
  void u32(std::uint32_t v) { le(v); }
  void u64(std::uint64_t v) { le(v); }
  std::uint64_t value() const { return h_; }

 private:
  std::uint64_t h_ = 0xcbf29ce484222325ULL;
};

// Appends one checkpoint: frames fed, every counter, every stock, every level and FIFO
// queue. Only the builder's public API is read, so internal layouts cannot change it.
void hash_checkpoint(Fnv1a& f, const ItchBookBuilder& b, std::uint64_t frames) {
  f.u64(frames);
  const ItchStats s = b.stats();
  f.u64(s.read.messages);
  for (const std::uint64_t n : s.read.by_type) f.u64(n);
  f.u64(s.read.unknown_types);
  f.u64(s.read.malformed);
  f.u64(s.read.trailing_bytes);
  f.u64(s.read.end_of_session ? 1 : 0);
  for (const std::uint64_t n :
       {s.truncated_bytes, s.unknown_refs, s.duplicate_refs, s.overfills, s.invalid, s.crossed,
        s.filtered, std::uint64_t{s.live_orders}, std::uint64_t{s.peak_live_orders},
        std::uint64_t{s.levels}, std::uint64_t{s.peak_levels}}) {
    f.u64(n);
  }
  for (std::uint32_t loc = 0; loc <= 0xffff; ++loc) {
    const StockInfo& st = b.stock(static_cast<std::uint16_t>(loc));
    f.u8(static_cast<std::uint8_t>(st.symbol.size()));
    for (const char c : st.symbol) f.u8(static_cast<std::uint8_t>(c));
    f.u8(static_cast<std::uint8_t>(st.trading_state));
    f.u64(st.trades);
    f.u64(st.volume);
    f.u32(st.last_price);
    f.u8(st.open_cross ? 1 : 0);
    f.u32(st.open_cross.value_or(0));
    f.u8(st.close_cross ? 1 : 0);
    f.u32(st.close_cross.value_or(0));
  }
  const OrderBook& book = b.book();
  const std::vector<std::uint16_t> locates = book.locates();
  f.u64(locates.size());
  for (const std::uint16_t loc : locates) {
    f.u16(loc);
    for (const Side side : {Side::Buy, Side::Sell}) {
      const std::vector<LevelView> levels = book.depth(loc, side, SIZE_MAX);
      f.u64(levels.size());
      for (const LevelView& lv : levels) {
        f.u32(lv.price);
        f.u64(lv.shares);
        f.u32(lv.orders);
        const auto queue = book.queue(loc, side, lv.price);
        f.u64(queue.size());
        for (const auto& [ref, shares] : queue) {
          f.u64(ref);
          f.u32(shares);
        }
      }
    }
  }
}

struct DigestResult {
  std::uint64_t frames = 0, checkpoints = 0, hash = 0;
};

// Untimed: feeds the span to a fresh builder in pieces that end at the frame boundary
// after every multiple of `every` frames (strictly inside the span) and at the span end,
// hashing a checkpoint after each. On mmap input every window is paged in before it is
// fed and released right after it (the builder copies any carried tail), so at most
// about one window of the file is resident, at checkpoints as well.
DigestResult run_digest(const Mapping& m, bool paged, std::uint64_t total_frames,
                        std::uint64_t every) {
  auto builder = std::make_unique<ItchBookBuilder>();
  Pager pager(m, paged);
  Walk w;
  Fnv1a fnv;
  DigestResult d;
  const auto feed = [&](std::size_t from, std::size_t to) {
    builder->feed(std::span<const std::uint8_t>(m.data + from, to - from));
  };
  while (total_frames - w.frames > every) {
    const std::uint64_t target = w.frames + every;
    advance(m, pager, w, target, feed);
    if (w.frames != target) fail("the digest walk ended early (the file changed?)");
    hash_checkpoint(fnv, *builder, w.frames);
    ++d.checkpoints;
  }
  advance(m, pager, w, total_frames, feed);
  if (w.frames != total_frames) fail("the digest walk ended early (the file changed?)");
  // Bytes after the last whole frame: trailing bytes after the marker, or an incomplete frame.
  for (std::size_t pos = w.pos; pos < m.size;) {
    pager.prepare(pos, kWindow);
    const std::size_t len = std::min(kWindow, m.size - pos);
    feed(pos, pos + len);
    pos += len;
    pager.release_before(pos);
  }
  pager.release_before(m.size);
  builder->finish();
  hash_checkpoint(fnv, *builder, w.frames);
  ++d.checkpoints;
  d.frames = w.frames;
  d.hash = fnv.value();
  return d;
}

// --- memory probe ----------------------------------------------------------------------------

const void* volatile probe_sink = nullptr;  // the pointer itself is volatile

// Dependent pointer chase over a random single cycle (Sattolo's algorithm, fixed seed) with
// one pointer per 64-byte line. Returns ns per load; huge_kib gets AnonHugePages while
// the buffer is mapped.
double probe(std::size_t bytes, bool huge, unsigned long long& huge_kib) {
  constexpr std::size_t kLine = 64, kHuge = std::size_t{2} << 20;
  const std::size_t rounded = huge ? (bytes + kHuge - 1) / kHuge * kHuge : bytes;
  const std::size_t map_bytes = huge ? rounded + kHuge : bytes;  // room to align to 2 MiB
  void* raw =
      ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) fail("cannot allocate the probe buffer");
  auto* buf = static_cast<std::uint8_t*>(raw);
  if (huge) {
    const auto addr = reinterpret_cast<std::uintptr_t>(raw);
    buf += (kHuge - addr % kHuge) % kHuge;
    ::madvise(buf, rounded, MADV_HUGEPAGE);
  } else {
    ::madvise(buf, bytes, MADV_NOHUGEPAGE);
  }
  const std::size_t lines = bytes / kLine;
  std::vector<std::uint32_t> next(lines);
  std::iota(next.begin(), next.end(), 0u);
  std::mt19937_64 rng(20261113);
  for (std::size_t i = lines - 1; i > 0; --i) std::swap(next[i], next[rng() % i]);  // Sattolo
  for (std::size_t i = 0; i < lines; ++i) {  // touches every line once
    const void* to = buf + std::size_t{next[i]} * kLine;
    std::memcpy(buf + i * kLine, &to, sizeof to);
  }
  const std::uint64_t loads = std::max<std::uint64_t>(std::uint64_t{1} << 24, 4 * lines);
  const void* p = buf;
  const auto t0 = Clock::now();
  for (std::uint64_t i = 0; i < loads; ++i) std::memcpy(&p, p, sizeof p);
  const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
  probe_sink = p;
  huge_kib = anon_huge_kib();
  ::munmap(raw, map_bytes);
  return ns / static_cast<double>(loads);
}

void mem_probe() {
  constexpr std::size_t kKiB = 1024, kMiB = kKiB * kKiB;
  for (const bool huge : {false, true}) {
    for (const std::size_t bytes : {32 * kKiB, 256 * kKiB, 1 * kMiB, 8 * kMiB, 32 * kMiB,
                                    128 * kMiB, 512 * kMiB}) {
      unsigned long long huge_kib = 0;
      const double ns = probe(bytes, huge, huge_kib);
      std::printf("MEMPROBE bytes=%zu pages=%s ns_per_load=%.2f anon_huge_kib=%llu\n", bytes,
                  huge ? "2m" : "4k", ns, huge_kib);
      std::fflush(stdout);
    }
  }
}

// --- command line ----------------------------------------------------------------------------

// Decimal unsigned integer; rejects signs, junk and overflow.
bool parse_u64(const char* s, std::uint64_t& out) {
  if (*s < '0' || *s > '9') return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || *end != '\0') return false;
  out = v;
  return true;
}

struct Passes {
  bool a = false, b = false, c = false, d = false, c2 = false;
  // The passes in the order they run, e.g. "a,b,d,c,c2", or "none".
  std::string list() const {
    std::string s;
    for (const auto& [on, name] : {std::pair{a, "a"}, std::pair{b, "b"}, std::pair{d, "d"},
                                   std::pair{c, "c"}, std::pair{c2, "c2"}}) {
      if (!on) continue;
      if (!s.empty()) s += ',';
      s += name;
    }
    return s.empty() ? "none" : s;
  }
};

// Comma-separated subset of a,b,d,c,c2, or "none". Order and repeats do not matter.
bool parse_passes(const std::string& arg, Passes& p) {
  p = {};
  if (arg == "none") return true;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = arg.find(',', start);
    const std::string name = arg.substr(start, comma == std::string::npos ? comma : comma - start);
    if (name == "a") {
      p.a = true;
    } else if (name == "b") {
      p.b = true;
    } else if (name == "c") {
      p.c = true;
    } else if (name == "d") {
      p.d = true;
    } else if (name == "c2") {
      p.c2 = true;
    } else {
      return false;
    }
    if (comma == std::string::npos) return true;
    start = comma + 1;
  }
}

struct Options {
  const char* path = nullptr;
  Passes passes{true, true, true};
  std::uint64_t repeat = 3;
  std::optional<std::uint64_t> prefix;
  bool in_ram = false, digest = false, mem_probe = false;
  std::uint64_t digest_every = 10'000'000;
  std::optional<std::uint64_t> cg_start, cg_count;
};

[[noreturn]] void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: taskset -c N %s FILE [--passes LIST] [--repeat N] [--prefix-messages N]\n"
               "           [--in-ram] [--digest] [--digest-every N] [--cg-start N --cg-count M]\n"
               "       %s --mem-probe\n"
               "  FILE: decompressed ITCH BinaryFILE. LIST: a subset of a,b,d,c,c2, or none.\n"
               "  --repeat N >= 1 runs of passes (a), (b) and (d); --prefix-messages N >= 1 "
               "frames.\n"
               "  --cg-start/--cg-count only with --passes b --repeat 1.\n"
               "  Pin to ONE core (taskset -c N): cycle-counter timings need a single CPU.\n",
               argv0, argv0);
  std::exit(2);
}

Options parse_options(int argc, char** argv) {
  Options o;
  bool ok = true;
  const auto number = [&](int& i, std::uint64_t& out, std::uint64_t min) {
    ok = ok && i + 1 < argc && parse_u64(argv[++i], out) && out >= min;
  };
  for (int i = 1; i < argc && ok; ++i) {
    const std::string arg = argv[i];
    std::uint64_t v = 0;
    if (arg == "--passes" && i + 1 < argc) {
      ok = parse_passes(argv[++i], o.passes);
    } else if (arg == "--repeat") {
      number(i, o.repeat, 1);
    } else if (arg == "--prefix-messages") {
      number(i, v, 1);
      o.prefix = v;
    } else if (arg == "--digest-every") {
      number(i, o.digest_every, 1);
    } else if (arg == "--cg-start") {
      number(i, v, 0);
      o.cg_start = v;
    } else if (arg == "--cg-count") {
      number(i, v, 1);
      o.cg_count = v;
    } else if (arg == "--in-ram") {
      o.in_ram = true;
    } else if (arg == "--digest") {
      o.digest = true;
    } else if (arg == "--mem-probe") {
      o.mem_probe = true;
    } else if (arg[0] != '-' && !o.path) {
      o.path = argv[i];
    } else {
      ok = false;
    }
  }
  ok = ok && (o.mem_probe ? argc == 2 : o.path != nullptr);
  ok = ok && o.repeat <= static_cast<std::uint64_t>(std::numeric_limits<long>::max());
  if (o.cg_start.has_value() != o.cg_count.has_value()) ok = false;
  if (o.cg_start && (o.passes.list() != "b" || o.repeat != 1)) ok = false;
  if (!ok) usage(argv[0]);
  if (o.cg_start && !HFT_BENCH_CACHEGRIND) fail("built without valgrind/cachegrind.h");
  return o;
}

void cachegrind_marker(std::size_t which) {
#if HFT_BENCH_CACHEGRIND
  if (which == 0) {
    CACHEGRIND_START_INSTRUMENTATION;
  } else {
    CACHEGRIND_STOP_INSTRUMENTATION;
  }
#else
  (void)which;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse_options(argc, argv);
  if (opt.mem_probe) {
    mem_probe();
    return 0;
  }
  const char* path = opt.path;
  const Passes& passes = opt.passes;
  const long repeat = static_cast<long>(opt.repeat);

  int fd = -1;
  const Mapping map = map_file(path, fd);
  std::printf("file: %.1f MiB mapped read-only (MAP_PRIVATE, MADV_SEQUENTIAL), consumed in %zu MiB "
              "windows, each pre-faulted before and released after its timed span\n",
              static_cast<double>(map.size) / (1024.0 * 1024.0), kWindow >> 20);

  // The span: the whole file, or the first --prefix-messages frames. Found before any
  // timing by walking the length prefixes (windowed, released behind).
  const Walk span = walk_frames(map, true, opt.prefix.value_or(UINT64_MAX));
  if (opt.prefix && span.frames < *opt.prefix) {
    std::fprintf(stderr, "bench_itch: %s has only %llu complete frames\n", path,
                 static_cast<ull>(span.frames));
    return 2;
  }
  if (span.messages == 0) fail("no complete ITCH frame in", path);
  const std::size_t span_bytes = opt.prefix ? span.pos : map.size;

  Mapping input{map.data, span_bytes};
  if (opt.in_ram) {
    if (span_bytes > (std::size_t{4} << 30)) {
      std::fprintf(stderr, "bench_itch: --in-ram span of %zu bytes exceeds 4 GiB\n", span_bytes);
      return 2;
    }
    input = copy_to_ram(fd, span_bytes, path);
    std::printf("input: %.1f MiB copied into RAM (anonymous mapping, MADV_NOHUGEPAGE, every page "
                "touched); the passes never page or release it\n",
                static_cast<double>(span_bytes) / (1024.0 * 1024.0));
  }
  ::close(fd);
  const bool paged = !opt.in_ram;  // the pager runs only over the file mapping
  const char* input_name = opt.in_ram ? "ram" : "mmap";

  // Cachegrind markers around frames [N, N + M) of pass (b).
  std::vector<std::size_t> cuts;
  if (opt.cg_start) {
    for (const std::uint64_t frames : {*opt.cg_start, *opt.cg_start + *opt.cg_count}) {
      const Walk w = walk_frames(input, paged, frames);
      if (w.frames < frames) {
        std::fprintf(stderr, "bench_itch: --cg-start + --cg-count exceeds the %llu frames used\n",
                     static_cast<ull>(span.frames));
        return 2;
      }
      cuts.push_back(w.pos);
    }
  }

  std::printf("BENCH input=%s span_bytes=%zu frames=%llu prefix_messages=%s passes=%s repeat=%ld\n",
              input_name, span_bytes, static_cast<ull>(span.frames),
              opt.prefix ? std::to_string(*opt.prefix).c_str() : "all", passes.list().c_str(),
              repeat);
  double peak_anon = rss_anon_mib();
  const auto no_cut = [](std::size_t) {};

  // (a) parse only
  std::uint64_t checksum = 0;
  itch::ReadStats parse_stats;
  if (passes.a) {
    std::printf("\n(a) parse only (checksum of every decoded field)\n");
    std::vector<PassResult> parse_runs;
    for (long k = 0; k < repeat; ++k) {
      ChecksumVisitor visitor;
      itch::ReadStats stats;
      const double calib = calib_ns();
      const PassResult r = run_pass(input, paged, visitor, stats, peak_anon, {}, no_cut);
      parse_runs.push_back(r);
      print_run(static_cast<std::size_t>(k + 1), stats.messages, r);
      print_result('a', static_cast<std::size_t>(k + 1), stats.messages, r, calib, input_name);
      checksum = visitor.sum;
      parse_stats = stats;
    }
    print_median(parse_stats.messages, parse_runs);
    std::printf("  checksum=%016llx\n", static_cast<ull>(checksum));
  }

  // (b) parse plus the full order book
  ItchStats book_stats;
  if (passes.b) {
    std::printf("\n(b) parse plus full order book\n");
    std::vector<PassResult> book_runs;
    for (long k = 0; k < repeat; ++k) {
      auto builder = std::make_unique<ItchBookBuilder>();
      const double calib = calib_ns();
      const PassResult r = run_pass(input, paged, *builder, builder->read_stats(), peak_anon,
                                    cuts, cachegrind_marker);
      book_stats = builder->stats();
      book_stats.truncated_bytes = r.left;
      book_runs.push_back(r);
      print_run(static_cast<std::size_t>(k + 1), book_stats.read.messages, r);
      print_result('b', static_cast<std::size_t>(k + 1), book_stats.read.messages, r, calib,
                   input_name);  // the builder is still alive: its huge pages count
#if HFTCORE_BOOK_STATS
      if (k + 1 == repeat) print_book_stats(builder->book().book_stats());
#endif
    }
    print_median(book_stats.read.messages, book_runs);
  }

  // (d) map and pool only
  std::size_t map_pool_live = 0, map_pool_peak = 0;
  if (passes.d) {
    std::printf("\n(d) map and pool only (the book's OrderMap and order pool; no levels, FIFO "
                "links, prints or symbol filter)\n");
    std::vector<PassResult> map_pool_runs;
    std::uint64_t messages = 0;
    for (long k = 0; k < repeat; ++k) {
      auto visitor = std::make_unique<MapPoolVisitor>();
      itch::ReadStats stats;
      const double calib = calib_ns();
      const PassResult r = run_pass(input, paged, *visitor, stats, peak_anon, {}, no_cut);
      map_pool_runs.push_back(r);
      print_run(static_cast<std::size_t>(k + 1), stats.messages, r);
      print_result('d', static_cast<std::size_t>(k + 1), stats.messages, r, calib, input_name);
      messages = stats.messages;
      map_pool_live = visitor->live();
      map_pool_peak = visitor->peak_live();
    }
    print_median(messages, map_pool_runs);
    std::printf("  live orders at the end=%zu  peak live orders=%zu\n", map_pool_live,
                map_pool_peak);
  }

  // (c) and (c2) per-message latency of dispatch() into the builder
  std::optional<LatencyRun> latency, latency_prefetch;
  if (passes.c) latency = run_latency<false>(input, paged, peak_anon, input_name);
  if (passes.c2) latency_prefetch = run_latency<true>(input, paged, peak_anon, input_name);

  // Cross-checks: every counter of the hand-driven walks of passes (c) and (c2) must equal
  // pass (b), pass (a)'s frame counters must equal pass (b)'s, and pass (d)'s live and peak
  // live orders must equal the book's.
  const bool ran_c = passes.c || passes.c2;
  bool consistent = true;
  std::string verdict;
  for (const auto& [name, run] : {std::pair{"c", &latency}, std::pair{"c2", &latency_prefetch}}) {
    if (!*run) continue;
    const bool same = same_stats((*run)->stats, book_stats);
    consistent = consistent && same;
    if (verdict.empty()) verdict = (*run)->verdict;
    if (passes.b) {
      std::printf("  pass (%s) counters match pass (b): %s\n", name, same ? "yes" : "NO");
    }
  }
  const bool parse_consistent = same_read(parse_stats, book_stats.read);
  const bool map_pool_consistent = map_pool_live == book_stats.live_orders &&
                                   map_pool_peak == book_stats.peak_live_orders;
  if (passes.a && passes.b) {
    std::printf("  pass (a) frame counters match pass (b): %s\n", parse_consistent ? "yes" : "NO");
  }
  if (passes.d && passes.b) {
    std::printf("  pass (d) live and peak live orders match pass (b): %s\n",
                map_pool_consistent ? "yes" : "NO");
  }

  // Totals from the full-book run (pass (b)).
  const ItchStats& s = book_stats;
  if (passes.b) {
    std::printf("\nbook after the file (pass (b))\n");
    std::printf("  messages=%llu  unknown types=%llu  malformed=%llu  trailing bytes=%llu  "
                "truncated bytes=%llu  end-of-session marker=%s\n",
                static_cast<ull>(s.read.messages), static_cast<ull>(s.read.unknown_types),
                static_cast<ull>(s.read.malformed), static_cast<ull>(s.read.trailing_bytes),
                static_cast<ull>(s.truncated_bytes), s.read.end_of_session ? "yes" : "no");
    std::printf("  unknown refs=%llu  duplicate refs=%llu  overfills=%llu  invalid=%llu  "
                "crossed=%llu  filtered=%llu\n",
                static_cast<ull>(s.unknown_refs), static_cast<ull>(s.duplicate_refs),
                static_cast<ull>(s.overfills), static_cast<ull>(s.invalid),
                static_cast<ull>(s.crossed), static_cast<ull>(s.filtered));
    std::printf("  live orders at the end=%zu  peak live orders=%zu  levels at the end=%zu  "
                "peak levels=%zu\n",
                s.live_orders, s.peak_live_orders, s.levels, s.peak_levels);
  }
  std::printf("  peak RSS=%.0f MiB (ru_maxrss; %s)  peak anonymous RSS=%.0f MiB (sampled outside "
              "timed spans; the books and buffers)\n",
              peak_rss_mib(),
              opt.in_ram ? "the input copy in RAM plus the books"
                         : "input windows are released after use, so this is about one window "
                           "plus the books",
              peak_anon);
  if (passes.a) std::printf("  parse-only checksum=%016llx\n", static_cast<ull>(checksum));

  // Untimed digest of every counter, stock and queue at checkpoints (frozen format).
  if (opt.digest) {
    const DigestResult d = run_digest(input, paged, span.frames, opt.digest_every);
    std::printf("DIGEST frames=%llu checkpoints=%llu every=%llu fnv1a64=%016llx\n",
                static_cast<ull>(d.frames), static_cast<ull>(d.checkpoints),
                static_cast<ull>(opt.digest_every), static_cast<ull>(d.hash));
  }

  const auto check = [](bool ran, bool ok) { return !ran ? "n/a" : ok ? "yes" : "no"; };
  std::printf("SELFCHECK c_matches_b=%s a_matches_b=%s d_matches_b=%s validate=%s\n",
              check(ran_c && passes.b, consistent), check(passes.a && passes.b, parse_consistent),
              check(passes.d && passes.b, map_pool_consistent),
              !ran_c ? "n/a" : verdict.empty() ? "ok" : "failed");
  const bool ok = (!(ran_c && passes.b) || consistent) &&
                  (!(passes.a && passes.b) || parse_consistent) &&
                  (!(passes.d && passes.b) || map_pool_consistent) && verdict.empty();
  return ok ? 0 : 1;
}
