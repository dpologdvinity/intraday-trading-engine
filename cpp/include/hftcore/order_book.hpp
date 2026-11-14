// Full-depth limit order book for every stock in an ITCH feed: an open-addressing map
// from order reference to a slot in an order pool, and per-stock (locate) bid and ask
// price levels holding FIFO queues of orders. Levels live in a pool of nodes that never
// move; each side keeps a sorted index of (price, node) pairs, and every order holds its
// level's node index, so only creating or dropping a level searches the index. The rules (partial executes keep queue
// position, replace goes to the back, empty levels are erased) are mirrored exactly by
// the Python reference in hft/itch.py.
//
// Built with HFTCORE_BOOK_STATS=1 (CMake option HFTCORE_BOOK_STATS), the map and the book
// also keep profiling counters (BookStats). Without it no counter code is compiled at all.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if HFTCORE_BOOK_STATS
#include <array>
#include <bit>
#endif

namespace hftcore {

enum class Side : char { Buy = 'B', Sell = 'S' };

struct LevelView {
  std::uint32_t price;
  std::uint64_t shares;
  std::uint32_t orders;
  bool operator==(const LevelView&) const = default;
};

#if HFTCORE_BOOK_STATS
// Count, sum, maximum and a log2 histogram of recorded values: bucket 0 holds the value 0,
// bucket k (k >= 1) holds values in [2^(k-1), 2^k).
struct Log2Histogram {
  std::uint64_t count = 0, sum = 0, max = 0;
  std::array<std::uint64_t, 65> buckets{};
  void record(std::uint64_t v) {
    ++count;
    sum += v;
    if (v > max) max = v;
    ++buckets[static_cast<std::size_t>(std::bit_width(v))];
  }
};

// OrderMap counters. Probe counts are slots inspected, the final match or empty slot
// included. Every call counts, OrderBook::validate()'s finds as well.
struct MapStats {
  Log2Histogram probe_find, probe_insert, probe_erase;
  Log2Histogram shift_erase;  // entries moved by the backward shift of one erase
  std::uint64_t grows = 0, slots_rehashed = 0;
};

// Order book counters. "Levels" are the price
// levels on the order's side of its stock (entries of its side index); "from back" counts
// the index entries behind the position where a level is inserted or erased (what the
// vector shifts); a book operation
// is one call of add, execute, cancel, remove or replace, rejected calls included. The
// map_* members are copied from the book's OrderMap by OrderBook::book_stats().
struct BookStats {
  Log2Histogram level_search_insert;     // levels on the side when insert_order searches
  Log2Histogram level_search_erase;      // ... when erase_order empties a level and searches
  Log2Histogram level_search_reduce;     // never recorded: partial reduces use the handle
  Log2Histogram level_insert_from_back;  // index.end() - it for each new level
  Log2Histogram level_erase_from_back;   // index.end() - it - 1 for each erased level
  Log2Histogram level_memmove_bytes;     // from_back * sizeof(LevelRef) of both
  Log2Histogram map_probe_find, map_probe_insert, map_probe_erase, map_shift_erase;
  Log2Histogram ref_age_find;    // largest ref added so far - ref, for book finds that hit
  Log2Histogram free_reuse_age;  // book operations since a reused pool slot was freed
  struct MapGrow {
    std::uint64_t grows = 0, slots_rehashed = 0;
  } map_grow;
  struct PoolGrowth {
    std::uint64_t appended = 0;       // insertions that appended a pool entry (no reuse)
    std::uint64_t reallocations = 0;  // pool capacity changes
    std::uint64_t bytes_copied = 0;   // entries moved by them, in bytes
  } pool_growth;
};
#endif

// ref -> pool index. Linear probing, home slot detail::mix(ref) & mask, backward-shift
// deletion (no tombstones), doubles when size + 1 > slots / 2 so probes stay short.
class OrderMap {
 public:
  static constexpr std::uint32_t kNone = 0xffffffffu;  // empty slot / absent ref

  // The slot count is rounded up to a power of two (at least 4).
  explicit OrderMap(std::size_t initial_slots = 1 << 16);

  // Inserts ref -> index (index must not be kNone); false if ref is already present.
  bool insert(std::uint64_t ref, std::uint32_t index);
  std::uint32_t find(std::uint64_t ref) const;  // kNone if absent
  bool erase(std::uint64_t ref);                // false if absent
  std::size_t size() const { return size_; }
  std::size_t slots() const { return slots_.size(); }
#if HFTCORE_BOOK_STATS
  const MapStats& stats() const { return stats_; }
#endif

 private:
  struct Slot {
    std::uint64_t ref = 0;
    std::uint32_t index = kNone;
  };
  std::size_t home(std::uint64_t ref) const;
  void grow();
  std::vector<Slot> slots_;
  std::size_t size_ = 0;
#if HFTCORE_BOOK_STATS
  mutable MapStats stats_;  // find() is const
#endif
};

// All stocks; per-locate sides are reached through a 65,536-entry array.
class OrderBook {
 public:
  enum class Result { Ok, UnknownRef, DuplicateRef, Overfill, Invalid };
  // `shares` is what was actually removed from the book (for replace: the new order's
  // shares). locate/side/price are zero/Buy/0 when the ref was unknown or rejected.
  struct Fill {
    Result result;
    std::uint16_t locate;
    Side side;
    std::uint32_t price;
    std::uint32_t shares;
  };

  OrderBook();

  Result add(std::uint64_t ref, std::uint16_t locate, Side side, std::uint32_t shares,
             std::uint32_t price);
  Fill execute(std::uint64_t ref, std::uint32_t shares);  // price = the order's price
  Fill cancel(std::uint64_t ref, std::uint32_t shares);
  Fill remove(std::uint64_t ref);  // D: shares = remaining shares
  Fill replace(std::uint64_t ref, std::uint64_t new_ref, std::uint32_t shares,
               std::uint32_t price);  // Fill describes the new order

  std::optional<LevelView> best(std::uint16_t locate, Side side) const;
  std::vector<LevelView> depth(std::uint16_t locate, Side side, std::size_t n) const;  // best first
  // (ref, shares) in FIFO order for one level; empty if the level does not exist.
  std::vector<std::pair<std::uint64_t, std::uint32_t>> queue(std::uint16_t locate, Side side,
                                                             std::uint32_t price) const;
  bool crossed(std::uint16_t locate) const;    // both sides present and bid >= ask
  std::vector<std::uint16_t> locates() const;  // sorted locates with live orders

  std::size_t live_orders() const { return live_; }
  std::size_t peak_live_orders() const { return peak_live_; }
  std::size_t levels() const { return levels_; }  // over all stocks and both sides
  std::size_t peak_levels() const { return peak_levels_; }

  // Checks every structural invariant; returns "" when they hold, else a description.
  std::string validate() const;

#if HFTCORE_BOOK_STATS
  const BookStats& book_stats() const;
#endif

 private:
  static constexpr std::uint32_t kNone = OrderMap::kNone;

  struct Order {
    std::uint64_t ref;
    std::uint32_t shares;
    std::uint32_t price;
    std::uint16_t locate;
    Side side;
    std::uint32_t prev;   // pool indices within the level queue, kNone at the ends
    std::uint32_t next;   // (a free pool entry reuses `next` as the free-list link)
    std::uint32_t level;  // node index of the order's level while the order is live
  };
  static_assert(sizeof(Order) == 32);
  // One price level. A node keeps its index for as long as the level exists; a free node
  // links the node free list through `next_free`.
  struct LevelNode {
    std::uint32_t price;
    std::uint32_t orders;
    std::uint64_t shares;
    std::uint32_t head;
    std::uint32_t tail;
    std::uint32_t next_free;
    std::uint32_t pad;
  };
  static_assert(sizeof(LevelNode) == 32);
  // One entry of a side's index of levels.
  struct LevelRef {
    std::uint32_t price;
    std::uint32_t node;
  };
  static_assert(sizeof(LevelRef) == 8);

 public:
  // Entry sizes of the order pool, the level node pool and a side index (for tests).
  static constexpr std::size_t kOrderBytes = sizeof(Order);
  static constexpr std::size_t kLevelNodeBytes = sizeof(LevelNode);
  static constexpr std::size_t kLevelRefBytes = sizeof(LevelRef);

 private:
  // Level indexes: bids sorted ascending and asks descending, so the best price is always
  // back().
  struct Sides {
    std::vector<LevelRef> bids, asks;
    bool touched = false;  // listed in touched_ (so scans skip the 65,536-entry array)
  };

  static Fill rejected(Result r) { return {r, 0, Side::Buy, 0, 0}; }
  std::vector<LevelRef>& side_levels(Sides& s, Side side) {
    return side == Side::Buy ? s.bids : s.asks;
  }
  const std::vector<LevelRef>& side_levels(const Sides& s, Side side) const {
    return side == Side::Buy ? s.bids : s.asks;
  }
  // The first index entry not before `price` in the side's order (may be end()): scans up
  // to kLinearScan entries from the back (the best price), then binary-searches the rest.
  static constexpr int kLinearScan = 8;
  static std::vector<LevelRef>::iterator lower(std::vector<LevelRef>& index, Side side,
                                               std::uint32_t price);
  static std::vector<LevelRef>::const_iterator lower(const std::vector<LevelRef>& index,
                                                     Side side, std::uint32_t price);
  LevelView view(const LevelRef& r) const {
    const LevelNode& n = nodes_[r.node];
    return {n.price, n.shares, n.orders};
  }
  void insert_order(std::uint64_t ref, std::uint16_t locate, Side side, std::uint32_t shares,
                    std::uint32_t price);
  void erase_order(std::uint32_t index);  // unlinks, drops an empty level, frees the slot
  Fill reduce(std::uint64_t ref, std::uint32_t shares);  // shared by execute and cancel
#if HFTCORE_BOOK_STATS
  void note_find(std::uint64_t ref, std::uint32_t index);  // ref_age_find for a hit
#endif

  OrderMap map_;
  std::vector<Order> pool_;
  std::uint32_t free_head_ = kNone;
  std::vector<LevelNode> nodes_;  // level node pool; live nodes are named by an index entry
  std::uint32_t free_node_ = kNone;
  std::vector<Sides> sides_;  // 65,536 entries
  std::vector<std::uint16_t> touched_;
  std::size_t live_ = 0, peak_live_ = 0, levels_ = 0, peak_levels_ = 0;
#if HFTCORE_BOOK_STATS
  mutable BookStats stats_;  // book_stats() refreshes the map_* members
  std::uint64_t ops_ = 0;    // book operations so far
  std::uint64_t max_ref_added_ = 0;
  std::vector<std::uint64_t> freed_at_;  // per pool entry: ops_ when it was last freed
#endif
};

}  // namespace hftcore
