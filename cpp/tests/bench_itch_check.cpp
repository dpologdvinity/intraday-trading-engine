// End-to-end check of the hftcore_bench_itch CLI (registered with ctest only when both
// tests and benchmarks are built). Writes a small synthetic BinaryFILE (three stocks with
// adds, partial and full executions, cancels, deletes and replaces, leaving live orders
// on several levels per side), runs the bench binary (given as argv[1]) and checks the
// machine-readable lines: BENCH, RESULT, SELFCHECK and DIGEST, the --in-ram copy (its
// digest must equal the mmap digest), --prefix-messages, --passes, the map-and-pool pass
// (d), the prefetching latency pass (c2) and the exit codes. Built with
// HFTCORE_BOOK_STATS (as the bench then is), it also checks the BOOK_STATS lines;
// otherwise it checks that there are none.
// No real exchange data is used.
#include <sys/wait.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Bytes {
  std::vector<std::uint8_t> v;
  Bytes& ch(char c) {
    v.push_back(static_cast<std::uint8_t>(c));
    return *this;
  }
  Bytes& be(std::uint64_t x, int n) {
    for (int i = n - 1; i >= 0; --i) v.push_back(static_cast<std::uint8_t>(x >> (8 * i)));
    return *this;
  }
  Bytes& text(std::string_view s, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) ch(i < s.size() ? s[i] : ' ');
    return *this;
  }
};

// Collects frames (2-byte length prefix, then the body) and counts them.
struct File {
  std::vector<std::uint8_t> bytes;
  std::size_t messages = 0;
  void add(const Bytes& b) {
    bytes.push_back(static_cast<std::uint8_t>(b.v.size() >> 8));
    bytes.push_back(static_cast<std::uint8_t>(b.v.size()));
    bytes.insert(bytes.end(), b.v.begin(), b.v.end());
    ++messages;
  }
};

Bytes header(char type, std::uint16_t locate) {
  Bytes b;
  b.ch(type).be(locate, 2).be(0, 2).be(1, 6);
  return b;
}

Bytes directory(std::uint16_t locate, std::string_view symbol) {
  Bytes b = header('R', locate);
  b.text(symbol, 8).ch('Q').ch('N').be(100, 4).ch('N').ch('C').text("", 2).ch('P').ch('N').ch('N');
  b.ch('1').ch('N').be(0, 4).ch('N');
  return b;
}

Bytes add(std::uint16_t locate, std::uint64_t ref, char side, std::uint32_t shares,
          std::string_view symbol, std::uint32_t price) {
  Bytes b = header('A', locate);
  b.be(ref, 8).ch(side).be(shares, 4).text(symbol, 8).be(price, 4);
  return b;
}

Bytes execute(std::uint16_t locate, std::uint64_t ref, std::uint32_t shares) {
  Bytes b = header('E', locate);
  b.be(ref, 8).be(shares, 4).be(ref + 1000, 8);
  return b;
}

Bytes execute_at(std::uint16_t locate, std::uint64_t ref, std::uint32_t shares,
                 std::uint32_t price) {
  Bytes b = header('C', locate);
  b.be(ref, 8).be(shares, 4).be(ref + 2000, 8).ch('Y').be(price, 4);
  return b;
}

Bytes cancel(std::uint16_t locate, std::uint64_t ref, std::uint32_t shares) {
  Bytes b = header('X', locate);
  b.be(ref, 8).be(shares, 4);
  return b;
}

Bytes remove(std::uint16_t locate, std::uint64_t ref) {
  Bytes b = header('D', locate);
  b.be(ref, 8);
  return b;
}

Bytes replace(std::uint16_t locate, std::uint64_t ref, std::uint64_t new_ref,
              std::uint32_t shares, std::uint32_t price) {
  Bytes b = header('U', locate);
  b.be(ref, 8).be(new_ref, 8).be(shares, 4).be(price, 4);
  return b;
}

// Three stocks, four rounds: per stock and round three bid and three ask levels with two
// orders each, then partial and full executions, cancels, deletes and replaces. Orders
// remain on several levels per side at the end. The file spans several 4 KiB pages, so a
// page released (zeroed) in the in-RAM buffer would change the digest. The end-of-session
// marker is appended.
File synthetic() {
  File f;
  const std::string_view symbols[] = {"AAPL", "MSFT", "NVDA"};
  for (std::uint16_t i = 0; i < 3; ++i) f.add(directory(static_cast<std::uint16_t>(i + 1), symbols[i]));
  for (std::uint32_t round = 0; round < 4; ++round) {
    for (std::uint16_t i = 0; i < 3; ++i) {
      const auto loc = static_cast<std::uint16_t>(i + 1);
      const std::uint32_t mid = 1000000u * (i + 1) + 1000 * round;
      const std::uint64_t base = 1000u * round + 100u * (i + 1);  // refs base+0 .. base+11
      for (std::uint32_t k = 0; k < 6; ++k) {
        const std::uint32_t step = 100 * (k / 2 + 1);
        f.add(add(loc, base + k, 'B', 100 + 10 * k, symbols[i], mid - step));
        f.add(add(loc, base + 6 + k, 'S', 200 + 10 * k, symbols[i], mid + step));
      }
    }
    for (std::uint16_t i = 0; i < 3; ++i) {
      const auto loc = static_cast<std::uint16_t>(i + 1);
      const std::uint32_t mid = 1000000u * (i + 1) + 1000 * round;
      const std::uint64_t base = 1000u * round + 100u * (i + 1);
      f.add(execute(loc, base + 0, 40));                         // partial execution
      f.add(execute(loc, base + 1, 110));                        // full execution
      f.add(execute_at(loc, base + 6, 50, mid + 90));            // partial, with a price
      f.add(cancel(loc, base + 7, 10));                          // partial cancel
      f.add(remove(loc, base + 2));                              // delete
      f.add(replace(loc, base + 8, base + 50, 300, mid + 400));  // replace to a new ask level
      f.add(add(loc, base + 60, 'B', 70, symbols[i], mid - 250));
    }
  }
  f.bytes.push_back(0);  // end-of-session marker
  f.bytes.push_back(0);
  return f;
}

struct Run {
  int status = -1;
  std::string out;
};

// Runs a shell command; stdout and stderr together, and the exit status.
Run run(const std::string& command) {
  Run r;
  std::FILE* pipe = popen((command + " 2>&1").c_str(), "r");
  if (!pipe) return r;
  char buf[4096];
  std::size_t got;
  while ((got = std::fread(buf, 1, sizeof buf, pipe)) > 0) r.out.append(buf, got);
  const int status = pclose(pipe);
  r.status = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return r;
}

int failures = 0;

void fail(const std::string& what, const Run& r) {
  std::fprintf(stderr, "FAILED: %s\n--- output (exit %d) ---\n%s\n---\n", what.c_str(), r.status,
               r.out.c_str());
  ++failures;
}

void expect_status(const Run& r, int status, const std::string& what) {
  if (r.status != status) fail(what + ": exit " + std::to_string(status), r);
}

void expect(const Run& r, const std::string& text, const std::string& what) {
  if (r.out.find(text) == std::string::npos) fail(what + ": missing '" + text + "'", r);
}

void expect_not(const Run& r, const std::string& text, const std::string& what) {
  if (r.out.find(text) != std::string::npos) fail(what + ": unexpected '" + text + "'", r);
}

// The whole "DIGEST ..." line, or "" if there is none.
std::string digest_line(const std::string& out) {
  const std::size_t at = out.rfind("\nDIGEST ");
  if (at == std::string::npos) return "";
  const std::size_t end = out.find('\n', at + 1);
  return out.substr(at + 1, end == std::string::npos ? std::string::npos : end - at - 1);
}

// Number of occurrences of text in out.
std::size_t occurrences(const std::string& out, const std::string& text) {
  std::size_t n = 0;
  for (std::size_t at = out.find(text); at != std::string::npos; at = out.find(text, at + 1)) ++n;
  return n;
}

// Position of text in out (npos if absent).
std::size_t where(const Run& r, const std::string& text) { return r.out.find(text); }

#if HFTCORE_BOOK_STATS
// The rest of the line after the first occurrence of prefix ("" if there is none).
std::string line_after(const std::string& out, const std::string& prefix) {
  const std::size_t at = out.find(prefix);
  if (at == std::string::npos) return "";
  const std::size_t from = at + prefix.size(), end = out.find('\n', from);
  return out.substr(from, end == std::string::npos ? std::string::npos : end - from);
}

// Checks the body of a "BOOK_STATS <name> count=<n> sum=<n> max=<n> log2=<k>:<c>,..." line:
// the buckets are ascending, at most 64, nonzero, and add up to the count.
bool histogram_line_ok(const std::string& body) {
  unsigned long long count = 0, sum = 0, max = 0;
  int used = 0;
  if (std::sscanf(body.c_str(), "count=%llu sum=%llu max=%llu log2=%n", &count, &sum, &max,
                  &used) != 3 ||
      used == 0) {
    return false;
  }
  std::string rest = body.substr(static_cast<std::size_t>(used));
  unsigned long long total = 0;
  long last = -1;
  while (!rest.empty()) {
    unsigned long k = 0, n = 0;
    int got = 0;
    if (std::sscanf(rest.c_str(), "%lu:%lu%n", &k, &n, &got) != 2) return false;
    if (static_cast<long>(k) <= last || k > 64 || n == 0) return false;
    last = static_cast<long>(k);
    total += n;
    rest = rest.substr(static_cast<std::size_t>(got));
    if (!rest.empty()) {
      if (rest[0] != ',') return false;
      rest = rest.substr(1);
    }
  }
  return total == count && (count == 0 || max <= sum);
}
#endif

// Checks one full run of passes a, b and c with two repeats and the digest.
void check_full_run(const Run& r, const std::string& input, std::size_t messages,
                    std::size_t frames, std::size_t span, std::size_t checkpoints) {
  const std::string what = "--passes a,b,c on " + input;
  const std::string n = std::to_string(messages);
  expect_status(r, 0, what);
  expect(r, "BENCH input=" + input + " span_bytes=" + std::to_string(span) +
                " frames=" + std::to_string(frames) + " prefix_messages=all passes=a,b,c repeat=2\n",
         what);
  for (const char* pass : {"a", "b"}) {
    for (const char* k : {"1", "2"}) {
      expect(r, std::string("RESULT pass=") + pass + " run=" + k + " messages=" + n + " ", what);
    }
  }
  expect_not(r, "RESULT pass=a run=3", what);
  expect(r, "RESULT pass=c run=1 type=all n=" + n + " ", what);
  for (const char* type : {"A", "D", "U", "E", "X"}) {
    expect(r, std::string("RESULT pass=c run=1 type=") + type + " n=", what);
  }
  expect_not(r, "RESULT pass=c2", what);
  expect(r, " input=" + input + "\n", what);
  expect(r, "SELFCHECK c_matches_b=yes a_matches_b=yes d_matches_b=n/a validate=ok\n", what);
  expect(r, "DIGEST frames=" + std::to_string(frames) + " checkpoints=" +
                std::to_string(checkpoints) + " every=7 fnv1a64=",
         what);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s BENCH_BINARY TEMP_FILE\n", argv[0]);
    return 2;
  }
  const std::string bench = argv[1], file = argv[2];
  const File f = synthetic();
  std::FILE* out = std::fopen(file.c_str(), "wb");
  if (!out || std::fwrite(f.bytes.data(), 1, f.bytes.size(), out) != f.bytes.size()) {
    std::fprintf(stderr, "cannot write %s\n", file.c_str());
    return 2;
  }
  std::fclose(out);
  const std::size_t messages = f.messages, frames = messages + 1;  // + end-of-session marker
  const std::size_t checkpoints = (frames + 6) / 7;
  const std::string cmd = bench + " " + file;

  const Run mapped = run(cmd + " --passes a,b,c --repeat 2 --digest --digest-every 7");
  check_full_run(mapped, "mmap", messages, frames, f.bytes.size(), checkpoints);
  const Run in_ram = run(cmd + " --passes a,b,c --repeat 2 --digest --digest-every 7 --in-ram");
  check_full_run(in_ram, "ram", messages, frames, f.bytes.size(), checkpoints);
  const std::string digest = digest_line(mapped.out);
  if (digest.empty() || digest != digest_line(in_ram.out)) {
    fail("the in-RAM digest differs from the mmap digest", in_ram);
  }

  // The default invocation still runs passes (a), (b) and (c).
  const Run plain = run(cmd + " --repeat 1");
  expect_status(plain, 0, "default passes");
  for (const char* text : {"(a) parse only", "(b) parse plus full order book",
                           "(c) per-message latency", "passes=a,b,c repeat=1",
                           "SELFCHECK c_matches_b=yes a_matches_b=yes"}) {
    expect(plain, text, "default passes");
  }
  expect_not(plain, "DIGEST", "default passes");
  expect_not(plain, "(c2)", "default passes");

  // A prefix inside the file: BENCH counts it, and the book (so the digest) differs.
  const std::size_t prefix = 100;
  const Run cut = run(cmd + " --prefix-messages " + std::to_string(prefix) +
                      " --passes a,b --repeat 1 --digest --digest-every 7");
  expect_status(cut, 0, "--prefix-messages inside the file");
  expect(cut, " frames=" + std::to_string(prefix) + " prefix_messages=" + std::to_string(prefix) +
                  " ",
         "--prefix-messages inside the file");
  expect(cut, "RESULT pass=b run=1 messages=" + std::to_string(prefix) + " ",
         "--prefix-messages inside the file");
  const std::string cut_digest = digest_line(cut.out);
  if (cut_digest.empty() || cut_digest == digest) {
    fail("the prefix digest should exist and differ from the whole-file digest", cut);
  }
  // The same prefix copied into RAM gives the same digest.
  const Run cut_ram = run(cmd + " --prefix-messages " + std::to_string(prefix) +
                          " --passes none --digest --digest-every 7 --in-ram");
  if (digest_line(cut_ram.out) != cut_digest) fail("in-RAM prefix digest differs", cut_ram);

  // Every frame including the end-of-session marker is a valid prefix; one more is not.
  const Run whole = run(cmd + " --prefix-messages " + std::to_string(frames) +
                        " --passes none --digest --digest-every 7");
  expect_status(whole, 0, "--prefix-messages = all frames");
  if (digest_line(whole.out) != digest) fail("the all-frames prefix digest differs", whole);
  const Run too_long = run(cmd + " --prefix-messages " + std::to_string(frames + 1));
  expect_status(too_long, 2, "--prefix-messages beyond the file");
  expect(too_long, "has only " + std::to_string(frames) + " complete frames",
         "--prefix-messages beyond the file");

  // Pass lists.
  expect_status(run(cmd + " --passes x"), 2, "--passes x");
  expect_status(run(cmd + " --passes a,x"), 2, "--passes a,x");
  const Run none = run(cmd + " --passes none --digest");
  expect_status(none, 0, "--passes none --digest");
  expect(none, "passes=none", "--passes none --digest");
  expect(none, "DIGEST frames=" + std::to_string(frames) + " checkpoints=1 every=10000000 ",
         "--passes none --digest");
  expect(none, "SELFCHECK c_matches_b=n/a a_matches_b=n/a d_matches_b=n/a validate=n/a",
         "--passes none --digest");
  expect_not(none, "RESULT", "--passes none --digest");
  const Run reordered = run(cmd + " --passes c,a --repeat 1");
  expect_status(reordered, 0, "--passes c,a");
  expect(reordered, "passes=a,c ", "--passes c,a");
  expect(reordered, "SELFCHECK c_matches_b=n/a a_matches_b=n/a", "--passes c,a");

  // Pass (d), map and pool only: runs after (b) and before (c), whatever the list order,
  // and must end with pass (b)'s live and peak live order counts.
  const std::string n = std::to_string(messages);
  const Run abd = run(cmd + " --passes d,b,a --repeat 2");
  expect_status(abd, 0, "--passes d,b,a");
  expect(abd, "passes=a,b,d repeat=2\n", "--passes d,b,a");
  expect(abd, "(d) map and pool only", "--passes d,b,a");
  for (const char* k : {"1", "2"}) {
    expect(abd, std::string("RESULT pass=d run=") + k + " messages=" + n + " ns_per_msg=",
           "--passes d,b,a");
  }
  if (occurrences(abd.out, "RESULT pass=d ") != 2) fail("two RESULT pass=d lines expected", abd);
  expect(abd, "SELFCHECK c_matches_b=n/a a_matches_b=yes d_matches_b=yes validate=n/a\n",
         "--passes d,b,a");
  if (!(where(abd, "RESULT pass=b run=2") < where(abd, "RESULT pass=d run=1"))) {
    fail("pass (d) should run after pass (b)", abd);
  }
  const Run every = run(cmd + " --passes c,d,b,a --repeat 1");
  expect_status(every, 0, "--passes c,d,b,a");
  expect(every, "passes=a,b,d,c repeat=1\n", "--passes c,d,b,a");
  expect(every, "SELFCHECK c_matches_b=yes a_matches_b=yes d_matches_b=yes validate=ok\n",
         "--passes c,d,b,a");
  if (!(where(every, "RESULT pass=d run=1") < where(every, "RESULT pass=c run=1"))) {
    fail("pass (d) should run before pass (c)", every);
  }
  const Run d_only = run(cmd + " --passes d --repeat 1");
  expect_status(d_only, 0, "--passes d");
  expect(d_only, "RESULT pass=d run=1 messages=" + n + " ", "--passes d");
  expect(d_only, "SELFCHECK c_matches_b=n/a a_matches_b=n/a d_matches_b=n/a validate=n/a",
         "--passes d");
#if HFTCORE_BOOK_STATS
  // The counters belong to pass (b): printed before pass (d), never by pass (d) alone.
  if (!(where(abd, "BOOK_STATS level_search_insert ") < where(abd, "RESULT pass=d run=1"))) {
    fail("BOOK_STATS should come before pass (d)", abd);
  }
  expect_not(d_only, "BOOK_STATS", "--passes d");
#endif

  // Pass (c2), per-message latency with the prefetch hooks issued outside the timed
  // region: runs last, whatever the list order; its counters must equal pass (b)'s
  // (c_matches_b covers (c) and (c2)) and its book must validate.
  const Run c2 = run(cmd + " --passes c2,b,c --repeat 1");
  expect_status(c2, 0, "--passes c2,b,c");
  expect(c2, "passes=b,c,c2 repeat=1\n", "--passes c2,b,c");
  expect(c2, "(c2) per-message latency", "--passes c2,b,c");
  expect(c2, "RESULT pass=c2 run=1 type=all n=" + n + " ", "--passes c2,b,c");
  for (const char* type : {"A", "D", "U", "E", "X"}) {
    expect(c2, std::string("RESULT pass=c2 run=1 type=") + type + " n=", "--passes c2,b,c");
  }
  if (occurrences(c2.out, "RESULT pass=c2 ") != 6) fail("six RESULT pass=c2 lines expected", c2);
  if (occurrences(c2.out, "RESULT pass=c ") != 6) fail("six RESULT pass=c lines expected", c2);
  expect(c2, "SELFCHECK c_matches_b=yes a_matches_b=n/a d_matches_b=n/a validate=ok\n",
         "--passes c2,b,c");
  if (!(where(c2, "RESULT pass=c run=1 type=X") < where(c2, "RESULT pass=c2 run=1 type=all"))) {
    fail("pass (c2) should run after pass (c)", c2);
  }
  const Run c2_only = run(cmd + " --passes c2 --repeat 1");
  expect_status(c2_only, 0, "--passes c2");
  expect(c2_only, "passes=c2 repeat=1\n", "--passes c2");
  expect(c2_only, "RESULT pass=c2 run=1 type=all n=" + n + " ", "--passes c2");
  expect_not(c2_only, "RESULT pass=c ", "--passes c2");
  expect(c2_only, "SELFCHECK c_matches_b=n/a a_matches_b=n/a d_matches_b=n/a validate=ok\n",
         "--passes c2");
  expect_status(run(cmd + " --passes c3"), 2, "--passes c3");

  // Order book counters: printed once, after pass (b)'s last run, only in a counters build.
  const Run ab = run(cmd + " --passes a,b --repeat 2");
  expect_status(ab, 0, "--passes a,b");
#if HFTCORE_BOOK_STATS
  const char* histograms[] = {"level_search_insert", "level_search_erase", "level_search_reduce",
                              "level_insert_from_back", "level_erase_from_back",
                              "level_memmove_bytes", "map_probe_find", "map_probe_insert",
                              "map_probe_erase", "map_shift_erase", "ref_age_find",
                              "free_reuse_age"};
  for (const char* name : histograms) {
    const std::string prefix = std::string("BOOK_STATS ") + name + " ";
    if (occurrences(ab.out, prefix) != 1) fail(prefix + "should appear once", ab);
    if (!histogram_line_ok(line_after(ab.out, prefix))) fail(prefix + "malformed", ab);
  }
  for (const char* name : {"map_grow", "pool_growth"}) {
    const std::string prefix = std::string("BOOK_STATS ") + name + " ";
    if (occurrences(ab.out, prefix) != 1) fail(prefix + "should appear once", ab);
  }
  if (!(where(ab, "RESULT pass=b run=2") < where(ab, "BOOK_STATS level_search_insert "))) {
    fail("BOOK_STATS should follow pass (b)'s last run", ab);
  }
  // 12 adds, 1 replace and 1 more add per stock and round: 3 * 4 * 14 = 168 insertions.
  expect(ab, "BOOK_STATS level_search_insert count=168 ", "BOOK_STATS");
  expect(ab, "BOOK_STATS map_probe_insert count=168 ", "BOOK_STATS");
  expect(ab, "BOOK_STATS map_grow grows=0 slots_rehashed=0\n", "BOOK_STATS");
  expect(ab, "BOOK_STATS pool_growth appended=", "BOOK_STATS");
  expect(ab, " reallocations=", "BOOK_STATS");
  expect(ab, " bytes_copied=", "BOOK_STATS");
  expect_not(none, "BOOK_STATS", "--passes none --digest");
#else
  expect_not(ab, "BOOK_STATS", "a build without HFTCORE_BOOK_STATS");
#endif

  // Cachegrind markers: only with --passes b --repeat 1.
  const Run cg = run(cmd + " --passes b --repeat 1 --cg-start 10 --cg-count 20");
  if (cg.out.find("built without valgrind/cachegrind.h") == std::string::npos) {
    expect_status(cg, 0, "--cg-start/--cg-count");
    expect(cg, "RESULT pass=b run=1 messages=" + std::to_string(messages) + " ", "--cg-start");
  } else {
    expect_status(cg, 2, "--cg-start without cachegrind.h");
  }
  expect_status(run(cmd + " --passes a,b --repeat 1 --cg-start 1 --cg-count 2"), 2,
                "--cg-start with pass a");
  expect_status(run(cmd + " --passes b --repeat 1 --cg-start 1"), 2, "--cg-start alone");

  // Usage errors.
  expect_status(run(cmd + " --prefix-messages 0"), 2, "--prefix-messages 0");
  expect_status(run(cmd + " --digest-every 0 --digest"), 2, "--digest-every 0");
  expect_status(run(bench), 2, "no file");

  std::remove(file.c_str());
  return failures ? 1 : 0;
}
