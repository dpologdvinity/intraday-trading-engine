// Unit tests for the opt-in order book counters (HFTCORE_BOOK_STATS builds): the log2
// histogram's buckets, the order map's grow counters, and small book scenarios (three
// levels, an insert in the middle, an erase at the back, colliding refs with known probe
// lengths, reuse of freed pool slots) in which every counter has a hand-derived value.
// Without the counters the file holds one skipped test case.
#include <catch2/catch_test_macros.hpp>

#if HFTCORE_BOOK_STATS

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "hftcore/order_book.hpp"

using namespace hftcore;
using Result = OrderBook::Result;

namespace {

constexpr std::uint16_t kLoc = 7;
constexpr std::size_t kMapSlots = std::size_t{1} << 16;  // the book's map: OrderMap's default
// sizeof(OrderBook::Order) and sizeof(OrderBook::Level) (private): static_asserts next to
// those structs in order_book.hpp guard both values, so a size change fails to compile.
constexpr std::uint64_t kOrderBytes = 32;
constexpr std::uint64_t kLevelBytes = 32;

// The n-th ref (counting from 0) whose home slot in the book's map is `slot`.
std::uint64_t ref_at(std::size_t slot, int n = 0) {
  for (std::uint64_t r = 1;; ++r) {
    if (OrderMap::home_slot(r, kMapSlots - 1) == slot && n-- == 0) return r;
  }
}

// Checks h against the histogram of exactly `values` (in any order).
void check_hist(const char* name, const Log2Histogram& h,
                std::initializer_list<std::uint64_t> values) {
  Log2Histogram want;
  for (const std::uint64_t v : values) want.record(v);
  INFO(name);
  CHECK(h.count == want.count);
  CHECK(h.sum == want.sum);
  CHECK(h.max == want.max);
  CHECK(h.buckets == want.buckets);
}

}  // namespace

TEST_CASE("Log2Histogram puts 0 in bucket 0 and 2^(k-1) up to 2^k - 1 in bucket k",
          "[book_stats]") {
  constexpr std::uint64_t kTop = std::uint64_t{1} << 63;
  const std::array<std::pair<std::uint64_t, std::size_t>, 12> cases = {{
      {0, 0}, {1, 1}, {2, 2}, {3, 2}, {4, 3}, {7, 3}, {8, 4}, {1023, 10}, {1024, 11},
      {kTop - 1, 63}, {kTop, 64}, {std::numeric_limits<std::uint64_t>::max(), 64},
  }};
  for (const auto& [value, bucket] : cases) {
    Log2Histogram h;
    h.record(value);
    INFO("value " << value);
    CHECK(h.count == 1);
    CHECK(h.sum == value);
    CHECK(h.max == value);
    CHECK(h.buckets[bucket] == 1);
    CHECK(std::count(h.buckets.begin(), h.buckets.end(), 0u) == 64);
  }
  Log2Histogram h;
  for (const std::uint64_t v : {5, 6, 0, 9}) h.record(v);
  CHECK(h.count == 4);
  CHECK(h.sum == 20);
  CHECK(h.max == 9);
  CHECK(h.buckets[0] == 1);
  CHECK(h.buckets[3] == 2);
  CHECK(h.buckets[4] == 1);
}

TEST_CASE("OrderMap counts grows and the entries they rehash", "[book_stats]") {
  OrderMap m(8);  // grows when size + 1 > slots / 2
  for (std::uint64_t r = 1; r <= 4; ++r) REQUIRE(m.insert(r, 0));
  CHECK(m.stats().grows == 0);
  REQUIRE(m.insert(5, 0));  // 5 > 4: 8 -> 16 slots, 4 entries rehashed
  CHECK(m.stats().grows == 1);
  CHECK(m.stats().slots_rehashed == 4);
  for (std::uint64_t r = 6; r <= 9; ++r) REQUIRE(m.insert(r, 0));  // 9 > 8: 16 -> 32, 8 more
  CHECK(m.slots() == 32);
  CHECK(m.stats().grows == 2);
  CHECK(m.stats().slots_rehashed == 12);
  CHECK(m.stats().probe_insert.count == 9);
}

TEST_CASE("16 consecutive aligned refs take one probe each in an empty map", "[book_stats]") {
  // They fill one of the two 16-slot runs of a 32-slot map (16 entries need no growth), so
  // no insert, find or erase passes another entry; 16 random homes in 32 slots would collide.
  OrderMap m(32);
  const std::uint64_t base = std::uint64_t{329176400};  // a multiple of 16
  for (std::uint64_t i = 0; i < 16; ++i) REQUIRE(m.insert(base + i, 0));
  for (std::uint64_t i = 0; i < 16; ++i) REQUIRE(m.find(base + i) == 0);
  for (std::uint64_t i = 0; i < 16; ++i) REQUIRE(m.erase(base + i));
  CHECK(m.stats().probe_insert.max == 1);
  CHECK(m.stats().probe_find.max == 1);
  CHECK(m.stats().probe_erase.max == 1);
  CHECK(m.stats().probe_insert.count == 16);
  CHECK(m.stats().grows == 0);
}

TEST_CASE("Book counters have exact values on a small scenario", "[book_stats]") {
  REQUIRE(OrderMap().slots() == kMapSlots);
  // Home slots 100, 200, 300 and 600, and p and q colliding on slot 500 (p first).
  const std::uint64_t a = ref_at(100), b = ref_at(200), c = ref_at(300), d = ref_at(600);
  const std::uint64_t p = ref_at(500, 0), q = ref_at(500, 1);
  const Side buy = Side::Buy;  // bids are kept ascending: the best price is the back
  OrderBook book;
  // Pool slots: a 0, b 1, c 2, p 3, q 4. "op" counts add/execute/cancel/remove/replace calls.
  REQUIRE(book.add(a, kLoc, buy, 100, 100) == Result::Ok);  // op 1: first level
  REQUIRE(book.add(b, kLoc, buy, 100, 300) == Result::Ok);  // op 2: level 300 at the back
  REQUIRE(book.add(c, kLoc, buy, 100, 200) == Result::Ok);  // op 3: level 200 in the middle
  REQUIRE(book.add(p, kLoc, buy, 50, 200) == Result::Ok);   // op 4: joins level 200
  REQUIRE(book.add(q, kLoc, buy, 60, 300) == Result::Ok);   // op 5: q probes past p
  REQUIRE(book.execute(q, 10).result == Result::Ok);         // op 6: partial (level_of)
  REQUIRE(book.remove(p).result == Result::Ok);  // op 7: q shifts back into p's slot; frees 3
  REQUIRE(book.remove(b).result == Result::Ok);  // op 8: frees pool slot 1
  REQUIRE(book.cancel(q, 50).result == Result::Ok);  // op 9: erases level 300 (back); frees 4
  REQUIRE(book.add(d, kLoc, buy, 10, 250) == Result::Ok);  // op 10: reuses slot 4; back level
  REQUIRE(book.add(c, kLoc, buy, 10, 250) == Result::DuplicateRef);  // op 11
  const BookStats s = book.book_stats();  // a copy: validate()'s own map finds count too
  REQUIRE(book.validate().empty());

  check_hist("level_search_insert", s.level_search_insert, {0, 1, 2, 3, 3, 2});
  check_hist("level_search_erase", s.level_search_erase, {3, 3, 3});
  check_hist("level_search_reduce", s.level_search_reduce, {3});
  check_hist("level_insert_from_back", s.level_insert_from_back, {0, 0, 1, 0});
  check_hist("level_erase_from_back", s.level_erase_from_back, {0});
  check_hist("level_memmove_bytes", s.level_memmove_bytes, {0, 0, kLevelBytes, 0, 0});
  // Finds: ops 1-5 (duplicate checks; q's passes p), 6-9, 10 and 11.
  check_hist("map_probe_find", s.map_probe_find, {1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1});
  check_hist("map_probe_insert", s.map_probe_insert, {1, 1, 1, 1, 2, 1});
  check_hist("map_probe_erase", s.map_probe_erase, {1, 1, 1});
  check_hist("map_shift_erase", s.map_shift_erase, {1, 0, 0});
  const std::uint64_t m5 = std::max({a, b, c, p, q}), m10 = std::max(m5, d);
  check_hist("ref_age_find", s.ref_age_find, {m5 - q, m5 - p, m5 - b, m5 - q, m10 - c});
  check_hist("free_reuse_age", s.free_reuse_age, {1});  // freed at op 9, reused at op 10
  CHECK(s.map_grow.grows == 0);
  CHECK(s.map_grow.slots_rehashed == 0);
  // Five appends; capacity changes as the standard library grows a vector of 32-B entries.
  std::vector<std::array<char, kOrderBytes>> reference;
  std::uint64_t reallocations = 0, bytes_copied = 0;
  for (int i = 0; i < 5; ++i) {
    const std::size_t capacity = reference.capacity(), size = reference.size();
    reference.emplace_back();
    if (reference.capacity() != capacity) {
      ++reallocations;
      bytes_copied += size * kOrderBytes;
    }
  }
  CHECK(s.pool_growth.appended == 5);
  CHECK(s.pool_growth.reallocations == reallocations);
  CHECK(s.pool_growth.bytes_copied == bytes_copied);
}

TEST_CASE("A replace counts both finds and reuses its own freed slot", "[book_stats]") {
  const std::uint64_t a = ref_at(100), b = ref_at(200);
  OrderBook book;
  REQUIRE(book.add(a, kLoc, Side::Sell, 100, 500) == Result::Ok);     // op 1
  REQUIRE(book.replace(a, b, 50, 400).result == Result::Ok);          // op 2
  REQUIRE(book.replace(a, b, 50, 400).result == Result::UnknownRef);  // op 3
  const BookStats s = book.book_stats();
  check_hist("map_probe_find", s.map_probe_find, {1, 1, 1, 1});  // a (add), a, b, a
  check_hist("ref_age_find", s.ref_age_find, {0});               // a is the largest ref so far
  check_hist("free_reuse_age", s.free_reuse_age, {0});           // freed and reused in op 2
  check_hist("level_search_erase", s.level_search_erase, {1});
  check_hist("level_erase_from_back", s.level_erase_from_back, {0});
  check_hist("level_insert_from_back", s.level_insert_from_back, {0, 0});
  CHECK(s.pool_growth.appended == 1);
  CHECK(book.best(kLoc, Side::Sell)->price == 400);
}

#else

TEST_CASE("Order book counters", "[book_stats]") { SKIP("built without HFTCORE_BOOK_STATS"); }

#endif
