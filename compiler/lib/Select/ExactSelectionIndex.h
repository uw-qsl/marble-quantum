#pragma once

#include "ExactSelection.h"
#include "marble/math/Searching.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <map>

namespace marble::select::exact_selection {

// A dynamic collection of balanced k-d trees. A bounding box can only rule out an exact comparison. Walks charge
// each visit before making it. A retain plans its removals and charges the rebuild before changing membership.
// Once that charge succeeds, the index applies the changes and returns the removed labels.
class PriceIndex {
public:
  PriceIndex(TargetPricing &prices, bool atRoot, bool fewestGates, Substitution substitution = {})
      : prices_(prices), atRoot_(atRoot), fewestGates_(fewestGates), substitution_(std::move(substitution)),
        matchingAlpha_(!atRoot && substitution_.requiresMatchingAlpha(fewestGates)) {}
  // Its members hold their places in its groups of exact values: it stays where it was made.
  PriceIndex(const PriceIndex &) = delete;
  PriceIndex &operator=(const PriceIndex &) = delete;
  PriceIndex(PriceIndex &&) = delete;
  PriceIndex &operator=(PriceIndex &&) = delete;
  ~PriceIndex() = default;
  struct TargetEstimate {
    math::Dyadic alpha;
    math::Dyadic alphaCost;
    math::Dyadic qubits;
    math::Dyadic gates;
    bool efficient;
  };

  using Visit = llvm::function_ref<bool(std::size_t)>;
  using ReadPrice = llvm::function_ref<const Price &(std::size_t)>;
  bool findDominator(const Price &query, Visit visit, std::size_t componentSteps = 0);
  // A projection schedules a proof. Only findDominator with an exact
  // predicate can establish that a bound is beaten.
  bool couldHaveDominator(const TargetEstimate &estimate);
  [[nodiscard]] bool empty() const { return live_.empty(); }
  [[nodiscard]] std::expected<std::optional<std::size_t>, math::Error> offer(std::size_t label, ReadPrice price);
  // The predicates only compare prices. An empty optional means membership stayed unchanged.
  [[nodiscard]] std::optional<llvm::SmallVector<std::size_t>>
  retain(std::size_t label, const Price &price, Visit coveredBy, Visit removes, std::size_t componentSteps = 0);
  [[nodiscard]] llvm::SmallVector<std::size_t> kept() const;

private:
  enum class Dimension : std::uint8_t {
    alpha,
    oppositeAlpha,
    cost,
    qubits,
    width,
    ancillas,
    peak,
    gates,
    efficiency,
    componentSteps,
    count
  };
  static constexpr auto dimensions = static_cast<std::size_t>(Dimension::count);
  // Each coordinate's end, exact (an enclosure's or a count's: Realization.h's Enclosure, countEnclosure).
  using Endpoint = std::array<math::Dyadic, dimensions>;
  // An exact end of a box's alphas: a closed value no member's alpha passes (none where unknown), and the far end of
  // that value's enclosure (its upper end for the least, its lower end for the greatest).
  struct AlphaEnd {
    math::XId value{};
    math::Dyadic inward;
  };
  struct Box {
    Endpoint lower;
    Endpoint upper;
    AlphaEnd leastAlpha;
    AlphaEnd greatestAlpha;
    // Whether a member's alpha is in no group of exact values (exactAlphas_), so that a matching query compares it
    // at a leaf.
    bool ungrouped = true;
  };
  struct Node {
    Box box;
    std::size_t firstChild = 0;
    std::optional<std::size_t> label{};
  };
  using Tree = llvm::SmallVector<Node, 0>;
  Box boxOf(const Price &price, std::size_t componentSteps = 0);
  // The exact order of two ends' values (unordered where either is none or exact arithmetic does not decide).
  [[nodiscard]] std::partial_ordering alphaOrder(const AlphaEnd &left, const AlphaEnd &right) const;
  [[nodiscard]] Box unite(const Box &left, const Box &right) const;
  [[nodiscard]] Tree build(llvm::ArrayRef<std::size_t> labels) const;
  struct Blocks {
    llvm::SmallVector<Tree, 1> trees;
    std::optional<std::size_t> onlyLabel;
    std::size_t insertions = 0;
    std::size_t live = 0;
  };
  // The general trees' members whose alpha is a closed value placed exactly among the others' (each comparison its
  // place needs decided by TargetPricing::compare), by that value, each value's members in trees of their own over
  // the other coordinates: a matching query whose alpha is placed searches its own value's trees and, in the general
  // trees, only the subtrees that hold an ungrouped member. A member whose place meets an undecided comparison stays
  // ungrouped, compared at the leaves. The values are searched by comparisons of the code's own (OrderedTree), the
  // same on every platform.
  using Groups = OrderedTree<std::pair<const math::XId, Blocks>>;
  // Whether left < right is decided (TargetPricing::compare); an undecided comparison answers false and is recorded
  // (undecidedOrder_).
  bool decidedLess(math::XId left, math::XId right);
  // Where a value's group is, or would go: `found` where a group holds an equal value; `placed` where every
  // comparison on the way was decided, so that no other group's value equals it.
  struct GroupPlace {
    Groups::iterator at;
    bool placed = false;
    bool found = false;
  };
  GroupPlace place(math::XId alpha);
  // A matching query's reading of the groups: its own value's group, if any, and whether its value was placed, so
  // that only the general trees' ungrouped members are left to compare.
  struct GroupedQuery {
    const Blocks *own = nullptr;
    bool placed = false;
  };
  bool walk(const Box &wanted, bool dominators, Visit visit, bool matchingAlpha, GroupedQuery grouped);
  // A retain charges the rebuilds it will make before it makes any (chargeBuild): these place members uncharged.
  void insert(Blocks &blocks, std::size_t label);
  void repack(Blocks &blocks);
  // A member removed from `blocks`: they are emptied, or repacked once half of their insertions are gone (repackDue).
  void retire(Blocks &blocks);
  // The members an insertion into trees of `insertions` places (the new one, and those of the trees it carries); and
  // whether trees of `insertions` with `live` members left are repacked.
  static std::size_t carried(std::size_t insertions);
  static bool repackDue(std::size_t insertions, std::size_t live);
  // Charges rebuilds that place `labels` members to the index's work and the meter: false where the meter refuses.
  bool chargeBuild(std::size_t labels);
  static std::optional<math::Dyadic> pointAlpha(const Box &box);
  Blocks &blocksOf(const Box &box);
  struct Member {
    Box box;
    std::optional<Groups::iterator> group;
  };

  TargetPricing &prices_;
  bool atRoot_;
  bool fewestGates_;
  Substitution substitution_;
  bool matchingAlpha_;
  llvm::DenseMap<std::size_t, Member> live_;
  Blocks blocks_;
  // A finite point enclosure certifies alpha exactly. A matching-alpha
  // query searches only points in its interval, plus the general trees for
  // all other enclosures. Every surviving comparison still runs at a leaf.
  std::map<math::Dyadic, Blocks> byAlpha_;
  Groups exactAlphas_;
  bool undecidedOrder_ = false; // a comparison decidedLess made since it was last cleared was not decided
};

} // namespace marble::select::exact_selection
