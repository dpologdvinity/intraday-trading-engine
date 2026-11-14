// Order map and order book implementation (see order_book.hpp for the rules).
#include "hftcore/order_book.hpp"

#include <algorithm>
#include <bit>
#include <functional>

#include "hftcore/id_set.hpp"

namespace hftcore {

// ---------------------------------------------------------------- OrderMap

OrderMap::OrderMap(std::size_t initial_slots)
    : slots_(std::bit_ceil(std::max<std::size_t>(initial_slots, 4))) {}

std::size_t OrderMap::home(std::uint64_t ref) const {
  return detail::mix(ref) & (slots_.size() - 1);
}

bool OrderMap::insert(std::uint64_t ref, std::uint32_t index) {
  if (size_ + 1 > slots_.size() / 2) grow();
  const std::size_t mask = slots_.size() - 1;
  std::size_t i = home(ref);
#if HFTCORE_BOOK_STATS
  std::uint64_t probes = 1;
#endif
  while (slots_[i].index != kNone) {
    if (slots_[i].ref == ref) {
#if HFTCORE_BOOK_STATS
      stats_.probe_insert.record(probes);
#endif
      return false;
    }
    i = (i + 1) & mask;
#if HFTCORE_BOOK_STATS
    ++probes;
#endif
  }
#if HFTCORE_BOOK_STATS
  stats_.probe_insert.record(probes);
#endif
  slots_[i] = {ref, index};
  ++size_;
  return true;
}

std::uint32_t OrderMap::find(std::uint64_t ref) const {
  const std::size_t mask = slots_.size() - 1;
  std::size_t i = home(ref);
#if HFTCORE_BOOK_STATS
  std::uint64_t probes = 1;
#endif
  while (slots_[i].index != kNone) {
    if (slots_[i].ref == ref) {
#if HFTCORE_BOOK_STATS
      stats_.probe_find.record(probes);
#endif
      return slots_[i].index;
    }
    i = (i + 1) & mask;
#if HFTCORE_BOOK_STATS
    ++probes;
#endif
  }
#if HFTCORE_BOOK_STATS
  stats_.probe_find.record(probes);
#endif
  return kNone;
}

bool OrderMap::erase(std::uint64_t ref) {
  const std::size_t mask = slots_.size() - 1;
  std::size_t i = home(ref);
#if HFTCORE_BOOK_STATS
  std::uint64_t probes = 1, shifted = 0;
#endif
  while (true) {
    if (slots_[i].index == kNone) {
#if HFTCORE_BOOK_STATS
      stats_.probe_erase.record(probes);
#endif
      return false;
    }
    if (slots_[i].ref == ref) break;
    i = (i + 1) & mask;
#if HFTCORE_BOOK_STATS
    ++probes;
#endif
  }
#if HFTCORE_BOOK_STATS
  stats_.probe_erase.record(probes);
#endif
  // Backward shift: pull later members of the probe chain into the hole unless their
  // home slot lies cyclically in (hole, candidate], which would break their lookup.
  std::size_t j = i;
  while (true) {
    j = (j + 1) & mask;
    if (slots_[j].index == kNone) break;
    const std::size_t k = home(slots_[j].ref);
    const bool stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
    if (stays) continue;
    slots_[i] = slots_[j];
    i = j;
#if HFTCORE_BOOK_STATS
    ++shifted;
#endif
  }
#if HFTCORE_BOOK_STATS
  stats_.shift_erase.record(shifted);
#endif
  slots_[i] = Slot{};
  --size_;
  return true;
}

void OrderMap::grow() {
  std::vector<Slot> old;
  old.swap(slots_);
  slots_.assign(old.size() * 2, Slot{});
  const std::size_t mask = slots_.size() - 1;
  for (const Slot& s : old) {
    if (s.index == kNone) continue;
    std::size_t i = home(s.ref);
    while (slots_[i].index != kNone) i = (i + 1) & mask;
    slots_[i] = s;
#if HFTCORE_BOOK_STATS
    ++stats_.slots_rehashed;
#endif
  }
#if HFTCORE_BOOK_STATS
  ++stats_.grows;
#endif
}

// --------------------------------------------------------------- OrderBook

OrderBook::OrderBook() : sides_(65536) {}

namespace {

// The first entry of [first, last) whose price is not `before` price. `before` is the
// side's order (std::less for bids, std::greater for asks), so the best price is at the
// back: up to `linear` entries are scanned from there (new orders and levels cluster near
// the best price), then the rest is binary-searched.
template <class It, class Before>
It lower_entry(It first, It last, std::uint32_t price, Before before, int linear) {
  It it = last;
  for (int k = 0; k < linear; ++k) {
    if (it == first || before((it - 1)->price, price)) return it;
    --it;
  }
  return std::lower_bound(first, it, price,
                          [before](const auto& r, std::uint32_t p) { return before(r.price, p); });
}

}  // namespace

std::vector<OrderBook::LevelRef>::iterator OrderBook::lower(std::vector<LevelRef>& index,
                                                            Side side, std::uint32_t price) {
  if (side == Side::Buy) {
    return lower_entry(index.begin(), index.end(), price, std::less<std::uint32_t>{},
                       kLinearScan);
  }
  return lower_entry(index.begin(), index.end(), price, std::greater<std::uint32_t>{},
                     kLinearScan);
}

std::vector<OrderBook::LevelRef>::const_iterator OrderBook::lower(
    const std::vector<LevelRef>& index, Side side, std::uint32_t price) {
  if (side == Side::Buy) {
    return lower_entry(index.begin(), index.end(), price, std::less<std::uint32_t>{},
                       kLinearScan);
  }
  return lower_entry(index.begin(), index.end(), price, std::greater<std::uint32_t>{},
                     kLinearScan);
}

void OrderBook::insert_order(std::uint64_t ref, std::uint16_t locate, Side side,
                             std::uint32_t shares, std::uint32_t price) {
  std::uint32_t index;
  if (free_head_ != kNone) {
    index = free_head_;
    free_head_ = pool_[index].next;
#if HFTCORE_BOOK_STATS
    stats_.free_reuse_age.record(ops_ - freed_at_[index]);
#endif
  } else {
    index = static_cast<std::uint32_t>(pool_.size());
#if HFTCORE_BOOK_STATS
    const std::size_t capacity = pool_.capacity();
#endif
    pool_.emplace_back();
#if HFTCORE_BOOK_STATS
    ++stats_.pool_growth.appended;
    if (pool_.capacity() != capacity) {
      ++stats_.pool_growth.reallocations;
      stats_.pool_growth.bytes_copied += std::uint64_t{index} * sizeof(Order);
    }
    freed_at_.push_back(0);
#endif
  }
  map_.insert(ref, index);
#if HFTCORE_BOOK_STATS
  if (ref > max_ref_added_) max_ref_added_ = ref;
#endif

  Sides& s = sides_[locate];
  if (!s.touched) {
    s.touched = true;
    touched_.push_back(locate);
  }
  auto& entries = side_levels(s, side);
#if HFTCORE_BOOK_STATS
  stats_.level_search_insert.record(entries.size());
#endif
  auto it = lower(entries, side, price);
  std::uint32_t node;
  if (it == entries.end() || it->price != price) {
#if HFTCORE_BOOK_STATS
    const auto from_back = static_cast<std::uint64_t>(entries.end() - it);
    stats_.level_insert_from_back.record(from_back);
    stats_.level_memmove_bytes.record(from_back * sizeof(LevelRef));
#endif
    if (free_node_ != kNone) {
      node = free_node_;
      free_node_ = nodes_[node].next_free;
    } else {
      node = static_cast<std::uint32_t>(nodes_.size());
      nodes_.emplace_back();
    }
    nodes_[node] = {price, 0, 0, kNone, kNone, kNone, 0};
    entries.insert(it, LevelRef{price, node});
    if (++levels_ > peak_levels_) peak_levels_ = levels_;
  } else {
    node = it->node;
  }
  LevelNode& l = nodes_[node];
  Order& o = pool_[index];
  o = {ref, shares, price, locate, side, l.tail, kNone, node};
  if (l.tail != kNone) {
    pool_[l.tail].next = index;
  } else {
    l.head = index;
  }
  l.tail = index;
  l.shares += shares;
  ++l.orders;
  if (++live_ > peak_live_) peak_live_ = live_;
}

void OrderBook::erase_order(std::uint32_t index) {
  Order& o = pool_[index];
  LevelNode& l = nodes_[o.level];
  if (o.prev != kNone) {
    pool_[o.prev].next = o.next;
  } else {
    l.head = o.next;
  }
  if (o.next != kNone) {
    pool_[o.next].prev = o.prev;
  } else {
    l.tail = o.prev;
  }
  l.shares -= o.shares;
  if (--l.orders == 0) {
    // Only a level that empties needs its index entry, to remove it.
    auto& entries = side_levels(sides_[o.locate], o.side);
#if HFTCORE_BOOK_STATS
    stats_.level_search_erase.record(entries.size());
#endif
    auto it = lower(entries, o.side, o.price);
#if HFTCORE_BOOK_STATS
    const auto from_back = static_cast<std::uint64_t>(entries.end() - it - 1);
    stats_.level_erase_from_back.record(from_back);
    stats_.level_memmove_bytes.record(from_back * sizeof(LevelRef));
#endif
    entries.erase(it);
    l.next_free = free_node_;
    free_node_ = o.level;
    --levels_;
  }
  map_.erase(o.ref);
  o.next = free_head_;
  free_head_ = index;
  --live_;
#if HFTCORE_BOOK_STATS
  freed_at_[index] = ops_;
#endif
}

OrderBook::Result OrderBook::add(std::uint64_t ref, std::uint16_t locate, Side side,
                                 std::uint32_t shares, std::uint32_t price) {
#if HFTCORE_BOOK_STATS
  ++ops_;
#endif
  if (shares == 0) return Result::Invalid;
  const std::uint32_t found = map_.find(ref);
#if HFTCORE_BOOK_STATS
  note_find(ref, found);
#endif
  if (found != kNone) return Result::DuplicateRef;
  insert_order(ref, locate, side, shares, price);
  return Result::Ok;
}

OrderBook::Fill OrderBook::reduce(std::uint64_t ref, std::uint32_t shares) {
#if HFTCORE_BOOK_STATS
  ++ops_;
#endif
  const std::uint32_t index = map_.find(ref);
#if HFTCORE_BOOK_STATS
  note_find(ref, index);
#endif
  if (index == kNone) return rejected(Result::UnknownRef);
  Order& o = pool_[index];
  Fill f{Result::Ok, o.locate, o.side, o.price, shares};
  if (shares == 0) return f;
  if (shares < o.shares) {
    nodes_[o.level].shares -= shares;
    o.shares -= shares;
    return f;
  }
  if (shares > o.shares) f.result = Result::Overfill;
  f.shares = o.shares;
  erase_order(index);
  return f;
}

OrderBook::Fill OrderBook::execute(std::uint64_t ref, std::uint32_t shares) {
  return reduce(ref, shares);
}

OrderBook::Fill OrderBook::cancel(std::uint64_t ref, std::uint32_t shares) {
  return reduce(ref, shares);
}

OrderBook::Fill OrderBook::remove(std::uint64_t ref) {
#if HFTCORE_BOOK_STATS
  ++ops_;
#endif
  const std::uint32_t index = map_.find(ref);
#if HFTCORE_BOOK_STATS
  note_find(ref, index);
#endif
  if (index == kNone) return rejected(Result::UnknownRef);
  const Order& o = pool_[index];
  Fill f{Result::Ok, o.locate, o.side, o.price, o.shares};
  erase_order(index);
  return f;
}

OrderBook::Fill OrderBook::replace(std::uint64_t ref, std::uint64_t new_ref, std::uint32_t shares,
                                   std::uint32_t price) {
#if HFTCORE_BOOK_STATS
  ++ops_;
#endif
  const std::uint32_t index = map_.find(ref);
#if HFTCORE_BOOK_STATS
  note_find(ref, index);
#endif
  if (index == kNone) return rejected(Result::UnknownRef);
  if (shares == 0) return rejected(Result::Invalid);
  if (new_ref != ref) {
    const std::uint32_t taken = map_.find(new_ref);
#if HFTCORE_BOOK_STATS
    note_find(new_ref, taken);
#endif
    if (taken != kNone) return rejected(Result::DuplicateRef);
  }
  const std::uint16_t locate = pool_[index].locate;
  const Side side = pool_[index].side;
  erase_order(index);
  insert_order(new_ref, locate, side, shares, price);
  return {Result::Ok, locate, side, price, shares};
}

std::optional<LevelView> OrderBook::best(std::uint16_t locate, Side side) const {
  const auto& entries = side_levels(sides_[locate], side);
  if (entries.empty()) return std::nullopt;
  return view(entries.back());
}

std::vector<LevelView> OrderBook::depth(std::uint16_t locate, Side side, std::size_t n) const {
  const auto& entries = side_levels(sides_[locate], side);
  std::vector<LevelView> out;
  out.reserve(std::min(n, entries.size()));
  for (auto it = entries.rbegin(); it != entries.rend() && out.size() < n; ++it) {
    out.push_back(view(*it));
  }
  return out;
}

std::vector<std::pair<std::uint64_t, std::uint32_t>> OrderBook::queue(std::uint16_t locate,
                                                                      Side side,
                                                                      std::uint32_t price) const {
  std::vector<std::pair<std::uint64_t, std::uint32_t>> out;
  const auto& entries = side_levels(sides_[locate], side);
  auto it = lower(entries, side, price);
  if (it == entries.end() || it->price != price) return out;
  for (std::uint32_t i = nodes_[it->node].head; i != kNone; i = pool_[i].next) {
    out.emplace_back(pool_[i].ref, pool_[i].shares);
  }
  return out;
}

bool OrderBook::crossed(std::uint16_t locate) const {
  const Sides& s = sides_[locate];
  return !s.bids.empty() && !s.asks.empty() && s.bids.back().price >= s.asks.back().price;
}

std::vector<std::uint16_t> OrderBook::locates() const {
  std::vector<std::uint16_t> out;
  for (std::uint16_t loc : touched_) {
    if (!sides_[loc].bids.empty() || !sides_[loc].asks.empty()) out.push_back(loc);
  }
  std::sort(out.begin(), out.end());
  return out;
}

#if HFTCORE_BOOK_STATS
void OrderBook::note_find(std::uint64_t ref, std::uint32_t index) {
  // A live ref was added, so it is at most the largest ref added.
  if (index != kNone) stats_.ref_age_find.record(max_ref_added_ - ref);
}

const BookStats& OrderBook::book_stats() const {
  const MapStats& m = map_.stats();
  stats_.map_probe_find = m.probe_find;
  stats_.map_probe_insert = m.probe_insert;
  stats_.map_probe_erase = m.probe_erase;
  stats_.map_shift_erase = m.shift_erase;
  stats_.map_grow = {m.grows, m.slots_rehashed};
  return stats_;
}
#endif

std::string OrderBook::validate() const {
  std::vector<char> seen(pool_.size(), 0);  // 1 = in a level queue, 2 = on the free list
  std::vector<char> node_seen(nodes_.size(), 0);  // 1 = named by an index entry, 2 = free
  std::size_t queued = 0, level_count = 0;

  for (std::uint16_t loc : touched_) {
    const Sides& s = sides_[loc];
    for (Side side : {Side::Buy, Side::Sell}) {
      const auto& entries = side_levels(s, side);
      for (std::size_t li = 0; li < entries.size(); ++li) {
        const LevelRef& r = entries[li];
        ++level_count;
        if (li > 0) {
          const std::uint32_t prev = entries[li - 1].price;
          const bool sorted = side == Side::Buy ? prev < r.price : prev > r.price;
          if (!sorted) return "levels not strictly sorted at locate " + std::to_string(loc);
        }
        if (r.node >= nodes_.size()) return "index entry names a node out of range";
        if (node_seen[r.node]) return "level node named by more than one index entry";
        node_seen[r.node] = 1;
        const LevelNode& l = nodes_[r.node];
        if (l.price != r.price) return "index entry price differs from its node";
        if (l.orders == 0) return "empty level at locate " + std::to_string(loc);
        std::uint64_t shares = 0;
        std::uint32_t count = 0, prev = kNone;
        for (std::uint32_t i = l.head; i != kNone; i = pool_[i].next) {
          if (i >= pool_.size()) return "queue index out of range";
          if (seen[i]) return "order in more than one place";
          seen[i] = 1;
          const Order& o = pool_[i];
          if (o.prev != prev) return "inconsistent prev link";
          if (o.locate != loc || o.side != side || o.price != l.price) {
            return "order filed under the wrong level";
          }
          if (o.level != r.node) return "order does not name its level's node";
          if (map_.find(o.ref) != i) return "live order missing from the map";
          shares += o.shares;
          ++count;
          prev = i;
          if (count > pool_.size()) return "queue cycle";
        }
        if (l.tail != prev) return "tail does not match the queue end";
        if (shares != l.shares) return "level shares differ from the queue sum";
        if (count != l.orders) return "level order count differs from the queue length";
        queued += count;
      }
    }
  }
  if (level_count != levels_) return "levels() differs from the level count";
  if (queued != live_) return "live_orders() differs from the queued orders";
  if (map_.size() != live_) return "map size differs from live orders";

  std::size_t free_count = 0;
  for (std::uint32_t i = free_head_; i != kNone; i = pool_[i].next) {
    if (i >= pool_.size() || seen[i]) return "free list corrupt";
    seen[i] = 2;
    ++free_count;
  }
  if (free_count + live_ != pool_.size()) return "pool slot neither live nor free";

  // Each index entry names a distinct node, so level_count is the number of live nodes.
  std::size_t free_nodes = 0;
  for (std::uint32_t i = free_node_; i != kNone; i = nodes_[i].next_free) {
    if (i >= nodes_.size() || node_seen[i]) return "level node free list corrupt";
    node_seen[i] = 2;
    ++free_nodes;
  }
  if (free_nodes + level_count != nodes_.size()) return "level node neither live nor free";
  return "";
}

}  // namespace hftcore
