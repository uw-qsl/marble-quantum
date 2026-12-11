#pragma once

// What a development check makes is kept apart from the compilation's. A development check (a meter scope charged to
// no meter: Context.h's ScopeKind::check) runs in one build and not another, so it must leave nothing behind that the
// compilation reads:
// - The entries of a hash-consed table (ApartTable). Were a check's values numbered among the compilation's own, every
//   value made after it would take another id in a build with the checks, and whatever reads ids as an order (a
//   product's factors, the side of an equation written first) or asks whether a value is new (a product's charge for
//   the monomials it makes) would read another program. So what a check makes is numbered from kMadeInACheck up, in a
//   part of its own, and is found only by a question asked while a check runs; outside one the same value is made
//   among the compilation's own, numbered as if no check had run, and counted where it is made. A check's values stay
//   for the table's life, so an id a check handed out remains the value it was; in builds with assertions, reading one
//   while no check runs is reported as an internal error (note_check_entry_read_outside).
// - The entries of a memo (Journaled): what a check memoized is erased at the end of the outermost check, and computed
//   and charged again outside it, as a build without the check does.

#include <cstdint>
#include <cstdlib> // unordered_dense.h calls abort()
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

namespace marble::math {

// Whether a development check runs on this thread now (MeterScope.cpp). A compilation and its checks run on one
// thread, so what is made or memoized meanwhile, in any Context or arena, is the check's.
[[nodiscard]] bool development_check_running();

} // namespace marble::math

namespace marble::math::detail {

// Notes that an entry `table` keeps for a development check was read while no check runs: the check's value has
// reached the compilation. The first such read on this thread is kept until taken (MeterScope.cpp).
void note_check_entry_read_outside(const char *table);
// The note's message, taken: a compilation's end and Context::internal_error report it as an internal error.
[[nodiscard]] std::optional<std::string> take_check_entry_read_outside();

// A memo's entries made while a check runs are erased at the end of the outermost check (MeterScope.cpp).
class Forgetting {
public:
  Forgetting(const Forgetting &) = delete;
  Forgetting &operator=(const Forgetting &) = delete;
  Forgetting(Forgetting &&) = delete;
  Forgetting &operator=(Forgetting &&) = delete;
  // Erases the entries made while a check ran.
  virtual void forget() = 0;

protected:
  Forgetting() = default;
  ~Forgetting() = default;
  // The memos holding entries of the check that runs, forgotten at its end: one joins at its first such entry, and
  // leaves when it is destroyed first.
  static void joinCheck(Forgetting *memo);
  static void leaveCheck(Forgetting *memo);
};

// A memo table of metered work. A memo stores every entry it does not have: no memory budget shapes a result, so an
// entry is never held against one, and no caller counts anything for it. A check's entries are forgotten at its end
// (Forgetting), so that a build with assertions spends what a release build does; a charged scope's entries (an
// optional candidate's, work every build does) are kept: their values are the same in every build, never a refusal.
template <class Map> class Journaled final : public Forgetting {
public:
  using key_type = typename Map::key_type;

  Journaled() = default;
  Journaled(const Journaled &) = delete;
  Journaled &operator=(const Journaled &) = delete;
  Journaled(Journaled &&) = delete;
  Journaled &operator=(Journaled &&) = delete;
  ~Journaled() {
    if (!journal_.empty()) {
      leaveCheck(this);
    }
  }

  template <class K> [[nodiscard]] auto find(const K &key) { return map_.find(key); }
  template <class K> [[nodiscard]] auto find(const K &key) const { return map_.find(key); }
  [[nodiscard]] auto end() { return map_.end(); }
  [[nodiscard]] auto end() const { return map_.end(); }

  // key → value, journaled while a check runs. Whether it is stored: not where the key has its entry already.
  template <class K, class V> bool memoize(K &&key, V &&value) {
    const auto out = map_.try_emplace(std::forward<K>(key), std::forward<V>(value));
    if (out.second && development_check_running()) {
      if (journal_.empty()) {
        joinCheck(this);
      }
      journal_.push_back(out.first->first);
    }
    return out.second;
  }

  void forget() final {
    for (const key_type &key : journal_) {
      map_.erase(key);
    }
    journal_.clear();
  }

private:
  Map map_;
  std::vector<key_type> journal_;
};

// A hash-consed table, its entries and its index by structural hash, a development check's kept apart.
template <class Entry> class ApartTable {
public:
  // The bit that marks a check's id. The compilation's own ids stay below it: 2^31 values are past any memory.
  static constexpr std::uint32_t kMadeInACheck = std::uint32_t{1} << 31U;

  // `table` names the table where a check's entry is read outside every check.
  explicit ApartTable(const char *table) : table_(table) {}

  [[nodiscard]] static bool made_in_a_check(std::uint32_t id) { return (id & kMadeInACheck) != 0; }
  [[nodiscard]] Entry &operator[](std::uint32_t id) {
    guard(id);
    return made_in_a_check(id) ? checks_.entries[id & ~kMadeInACheck] : own_.entries[id];
  }
  [[nodiscard]] const Entry &operator[](std::uint32_t id) const {
    guard(id);
    return made_in_a_check(id) ? checks_.entries[id & ~kMadeInACheck] : own_.entries[id];
  }
  // The compilation's own entries, by id.
  [[nodiscard]] const std::deque<Entry> &own() const { return own_.entries; }
  // Every entry made, in both parts: what an operation made is the growth of this.
  [[nodiscard]] std::size_t size() const { return own_.entries.size() + checks_.entries.size(); }

  // The id of the entry `same` accepts under `hash`: the compilation's own where it has one; while `checking`, else a
  // check's; none where neither has it.
  template <class Same>
  [[nodiscard]] std::optional<std::uint32_t> find(std::uint64_t hash, Same same,
                                                  bool checking = development_check_running()) const {
    if (const std::optional<std::uint32_t> own = own_.find(hash, same)) {
      return own;
    }
    if (checking) {
      if (const std::optional<std::uint32_t> made = checks_.find(hash, same)) {
        return *made | kMadeInACheck;
      }
    }
    return std::nullopt;
  }
  // Adds `entry`, which find did not find, under `hash`: to the checks' part while `checking`, else to the
  // compilation's. Its id. Neither part's deque moves what it holds, so references into either survive.
  std::uint32_t add(std::uint64_t hash, Entry entry, bool checking = development_check_running()) {
    const std::uint32_t id = append(std::move(entry), checking);
    (checking ? checks_ : own_).index_appended(hash);
    return id;
  }
  // Appends `entry` unindexed (an entry no question finds, or one of a table whose ids follow another's): its id.
  std::uint32_t append(Entry entry, bool checking = development_check_running()) {
    Part &part = checking ? checks_ : own_;
    part.entries.push_back(std::move(entry));
    part.next.push_back(kLast);
    const auto position = static_cast<std::uint32_t>(part.entries.size() - 1);
    return checking ? position | kMadeInACheck : position;
  }

private:
  static constexpr std::uint32_t kLast = std::numeric_limits<std::uint32_t>::max();
  struct Part {
    std::deque<Entry> entries;
    // Each entry's position under its hash: the newest by `first`, the others chained through `next`.
    ankerl::unordered_dense::map<std::uint64_t, std::uint32_t> first;
    std::vector<std::uint32_t> next;

    template <class Same> [[nodiscard]] std::optional<std::uint32_t> find(std::uint64_t hash, Same &same) const {
      const auto slot = first.find(hash);
      for (std::uint32_t at = slot == first.end() ? kLast : slot->second; at != kLast; at = next[at]) {
        if (same(entries[at])) {
          return at;
        }
      }
      return std::nullopt;
    }
    // Indexes the entry appended last under `hash`.
    void index_appended(std::uint64_t hash) {
      const auto position = static_cast<std::uint32_t>(entries.size() - 1);
      const auto [slot, made] = first.try_emplace(hash, position);
      if (!made) {
        next[position] = std::exchange(slot->second, position);
      }
    }
  };
  void guard([[maybe_unused]] std::uint32_t id) const {
#ifndef NDEBUG
    if (made_in_a_check(id) && !development_check_running()) {
      note_check_entry_read_outside(table_);
    }
#endif
  }

  const char *table_;
  Part own_;
  Part checks_;
};

} // namespace marble::math::detail
