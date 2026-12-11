#pragma once

// The frontier filter's index (SelectionFrontier.cpp's keep). A set's members that have values and a known α at the
// first target sit in a balanced tree ordered by the lower end of α's enclosure there, each node holding the least and
// the greatest T, R, qubits and Cliffords below it (their places, countPlace: monotone, so a pruned subtree holds no
// member the exact comparison would take) and the greatest upper end of α. A dominator of p has lower end at most
// p's upper end and T, R, qubits and Cliffords at most p's; a member p dominates has upper end at least p's lower end
// and those at least p's. Both searches descend only into subtrees whose aggregates allow it, so a candidate is
// compared only with the members that can lie on the other side of it, not with all. Members with no place (no
// values or no known α there) are kept in a list and always looked at. The set's vector is unordered: a member leaves
// it by a swap with the last (`slot`), and sets are put in the canonical order (Select/Order.h) where they are read.

#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Realization.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::select {

// The filter's work, counted so that a test can show the index looks at fewer members than all pairs: per insertion,
// the members and subtrees looked at (`looked`) and what the all-pairs filter would have looked at (`allPairs`, twice
// the set's size).
struct SkylineWork {
  std::uint64_t insertions = 0;
  std::uint64_t looked = 0;
  std::uint64_t allPairs = 0;
  std::uint64_t ties = 0; // members added with the lower end of one already in their index (broken by creation number)
  std::uint64_t adopted = 0; // members indexed by adopting a set (each a scan of the set)
  // a test sets it: each insertion is also decided by the all-pairs filter, and a difference is an internal error
  bool audit = false;
};

// A count's place as the index keys it, in countPlace's order (Realization.h): a count below 2^64 as that machine word,
// so that the comparisons a search makes at every node it passes are integer ones; a count at or past 2^64 by its place
// (exact below 2^kCountPlaceBits, +∞ past it), compared exactly. Every such place lies past every word.
class CountKey {
public:
  CountKey() = default; // 0
  [[nodiscard]] static CountKey word(std::uint64_t value) {
    CountKey out;
    out.word_ = value;
    return out;
  }
  // A place at or past 2^64 (countPlace's).
  [[nodiscard]] static CountKey wide(math::Dyadic place) {
    CountKey out;
    out.wide_ = std::make_shared<const math::Dyadic>(std::move(place));
    return out;
  }
  friend std::strong_ordering operator<=>(const CountKey &a, const CountKey &b) {
    if (!a.wide_ || !b.wide_) {
      return a.wide_ ? std::strong_ordering::greater : b.wide_ ? std::strong_ordering::less : a.word_ <=> b.word_;
    }
    return *a.wide_ <=> *b.wide_;
  }
  friend bool operator==(const CountKey &a, const CountKey &b) { return (a <=> b) == std::strong_ordering::equal; }

private:
  std::uint64_t word_ = 0;
  std::shared_ptr<const math::Dyadic> wide_; // null for a word

public:
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(word_)> + kKeptWords<decltype(wide_)>;
};
// A count's key (above); none where countPlace gives it no place (a count kept open and not proved past every placed
// count).
std::optional<CountKey> countKey(math::ExactExprs &x, const math::OpenInteger &count);

// One member as the index knows it: the first target's coordinates; its Cliffords where the cost model counts them, 0
// for every member otherwise (a coordinate that then prunes nothing).
struct SkylineMember {
  const Realization *realization = nullptr;
  std::size_t slot = 0; // its place in the set's vector
  bool keyed = false;
  math::Dyadic lo;
  math::Dyadic hi;
  CountKey t;
  CountKey r;
  CountKey qubits;
  CountKey cliffords;
  bool efficient = false;
  std::uint64_t serial = 0; // the realization's creation number: the order of equal lower ends
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(realization)> + kKeptWords<decltype(slot)> +
                                          kKeptWords<decltype(keyed)> + kKeptWords<decltype(lo)> +
                                          kKeptWords<decltype(hi)> + (kKeptWords<CountKey> * 4) +
                                          kKeptWords<decltype(efficient)> + kKeptWords<decltype(serial)>;
};
// Keyed where it has counts and a known α at the first target and each count has a place (countKey: a count kept
// open sits at +∞, where it is proved past every count placed below it).
SkylineMember memberOf(math::ExactExprs &x, const Realization &p, const Values &v, std::size_t slot, std::size_t target,
                       bool cliffords);

// The treap's priorities: a linear congruential generator (Knuth's constants) from this seed; the shape of the tree
// changes no answer, only the work.
inline constexpr std::uint64_t kTreapSeed = 0x9E3779B97F4A7C15ULL;

class Skyline {
public:
  using Visit = llvm::function_ref<bool(const SkylineMember &)>;

  Skyline();
  ~Skyline();
  Skyline(Skyline &&) noexcept;
  Skyline &operator=(Skyline &&) noexcept;
  Skyline(const Skyline &) = delete;
  Skyline &operator=(const Skyline &) = delete;

  [[nodiscard]] std::size_t size() const { return members_.size(); }
  // What keeping a member was paid with (pay), or that a join's working set holds it (hold), which add takes: no member
  // enters an index unaccounted for.
  class Paid {
  public:
    Paid(Paid &&) noexcept = default;
    Paid &operator=(Paid &&) noexcept = default;
    Paid(const Paid &) = delete;
    Paid &operator=(const Paid &) = delete;
    ~Paid() = default;

  private:
    friend class Skyline;
    explicit Paid(const Realization *realization) : realization_(realization) {}
    const Realization *realization_;
  };
  // Pays for keeping `m`, before the set changes: the realizations a frontier keeps first with it (firstKept), and its
  // entry in the index and the set, as storage the compilation keeps (math::Context::try_keep_storage, to `account`'s
  // work in force). Refused, the refusal is returned (recorded where that work reads its refusals) and nothing is
  // marked, so that the caller can give the member up there; paid, those realizations are marked charged, and a cache
  // filled on them later is charged as it is filled.
  [[nodiscard]] std::expected<Paid, math::Error> pay(const SkylineMember &m, const math::Context &account) const;
  // A join's working set (JoinSet, Frontier.h) holds `m` only while the join runs: nothing is charged or marked, and
  // the members the join hands on are paid for then (Selector::joined).
  [[nodiscard]] Paid hold(const SkylineMember &m) const { return Paid(m.realization); }
  // Adds the member paid for (pay) at the next place of the set (its slot is the set's size before it). True if a
  // keyed member with the same lower end is already in the index (a tie the creation number breaks); a realization
  // already in the index, or another than the one paid for, is an internal error.
  std::expected<bool, math::Error> add(const SkylineMember &m, Paid paid);
  // The member at `slot` leaves, the last member of the set taking its place (the set's vector does the same).
  std::expected<void, math::Error> removeSlot(std::size_t slot);
  [[nodiscard]] bool contains(const Realization *r) const { return members_.contains(r); }
  [[nodiscard]] const SkylineMember *member(const Realization *r) const {
    const auto it = members_.find(r);
    return it == members_.end() ? nullptr : &it->second;
  }
  // Calls visit for possible dominators or members p might dominate. The result says whether the visitor stopped the
  // search. Every subtree and unkeyed member is paid for before it is counted and visited.
  std::expected<bool, math::Error> dominators(const SkylineMember &p, const math::Context &account, SkylineWork &work,
                                              Visit visit) const {
    return search(p, true, account, work, visit);
  }
  std::expected<bool, math::Error> dominated(const SkylineMember &p, const math::Context &account, SkylineWork &work,
                                             Visit visit) const {
    return search(p, false, account, work, visit);
  }

  struct Node; // the tree's node (Skyline.cpp)

private:
  std::expected<bool, math::Error> search(const SkylineMember &p, bool above, const math::Context &account,
                                          SkylineWork &work, Visit visit) const;

  std::unordered_map<const Realization *, SkylineMember> members_;
  std::vector<SkylineMember *> places_;           // the set's vector, by slot
  std::array<std::unique_ptr<Node>, 2> keyed_;    // by the efficient mark
  std::vector<SkylineMember *> unkeyed_;          // in the order they came
  std::map<math::Dyadic, std::uint32_t> loCount_; // the keyed members by lower end
  std::uint64_t seed_ = kTreapSeed;
};

// The work of a selection's filters (the indexes are the Frontiers', Frontier.h).
struct Skylines {
  SkylineWork work;
};

// The grid's finest cells read 53 bits of a value's significand, the leading one among them, and its coarsest shift
// the binary exponent right by 11 (the cells the grid has always had).
inline constexpr int kMantissaBits = 53;
inline constexpr int kExponentBits = 11;

// A cell of the grid thinning uses (SelectionThin.cpp): the binary exponent of v and the top `bits` bits of its
// significand, the leading one the first of them (bits at most 52, so 51 below the leading one; the exponent alone,
// shifted right by −bits, for bits below 0), read from the exact value (Dyadic::exponent, leading_bits): the same on
// every platform, no logarithm. 0 and below: the lowest cell; +∞ (or an exponent past 64 bits): the highest.
using GridCell = std::pair<std::int64_t, std::uint64_t>;
GridCell gridCell(const math::Dyadic &v, int bits);

// The cost that breaks ties within a frontier thinning cell: T + weightR·R + weightC·Cliffords, exactly.
math::Integer thinningCost(const math::Integer &t, const math::Integer &r, const math::Integer &cliffords,
                           const math::Integer &weightR, const math::Integer &weightC);

} // namespace marble::select
