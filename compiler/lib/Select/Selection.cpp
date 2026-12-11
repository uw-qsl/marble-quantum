#include "Selection.h"
#include "Construct/ChildCircuit.h"

#include "CountClaim.h"
#include "Order.h"
#include "SelectionOrder.h"
#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include <set>

#include <algorithm>
#include <numeric>

namespace marble::select {

Selector::Selector(saturate::Seeded &seeded, Combine &combine, construct::MatchContext &match, compile::TargetSet sizes)
    : seeded_(seeded), combine_(combine), match_(match), sizes_(std::move(sizes)), targets_(sizes_.listed()),
      matrices_(seeded, match), scalars_(seeded, match), catalogue_(construct::catalogue()),
      fallbacks_(construct::fallbacks()),
      sizeGuards_(seeded.queries->context().budget().certificate_steps_per_size, targets_.size()) {
  match_.searchOutcome = &outcome_;
  match_.loads = [this](const normalize::Term &d, const normalize::Env &env, construct::LoaderOffers offers) {
    return loads(d, env, offers);
  };
  targetOrder_.resize(targets_.size());
  std::ranges::iota(targetOrder_, std::size_t{0});
  marble::sort(targetOrder_, [&](std::size_t a, std::size_t b) { return targets_[a].params < targets_[b].params; });
}

const std::vector<RealizationRef> &Selector::frontier(saturate::ClassId c) const {
  static const std::vector<RealizationRef> none;
  const auto found = frontiers_.find(seeded_.graph->find(c).value);
  if (found != frontiers_.end()) {
    return found->second;
  }
  if (!isPrivatePart(c) || wholePartFailed_) {
    return none;
  }
  // a sum's private part read by something other than its sum's joins: its whole frontier, priced now as every class
  // is (the pricing reads and fills this selector's memos, as the pricing of any class does)
  auto &self = const_cast<Selector &>(*this); // NOLINT(cppcoreguidelines-pro-type-const-cast)
  if (mlir::failed(self.priceWhole(c))) {
    self.wholePartFailed_ = true;
    return none;
  }
  const auto priced = frontiers_.find(seeded_.graph->find(c).value);
  return priced == frontiers_.end() ? none : priced->second;
}

std::size_t Selector::membersKept(saturate::ClassId c) const {
  const std::uint32_t id = seeded_.graph->find(c).value;
  if (const auto whole = frontiers_.find(id); whole != frontiers_.end()) {
    return whole->second.size();
  }
  const auto part = partsJoined_.find(id);
  return part == partsJoined_.end() ? 0 : part->second.size();
}

bool Selector::keeps(const Realization &p) const {
  const std::uint32_t id = seeded_.graph->find(p.cls).value;
  const auto holds = [&](const std::map<std::uint32_t, std::vector<RealizationRef>> &sets) {
    const auto found = sets.find(id);
    return found != sets.end() &&
           std::ranges::any_of(found->second, [&](const RealizationRef &member) { return member.get() == &p; });
  };
  return holds(frontiers_) || holds(partsJoined_);
}

mlir::LogicalResult Selector::priced(saturate::ClassId c, std::vector<RealizationRef> &set) {
  const bool madeByExploration = seeded_.graph->find(c).value >= seeded_.firstExplorationClass;
  std::optional<math::Error> cut;
  MARBLE_CHECK_OK(madeByExploration ? optional([&] { return candidates(c, set); }, &cut) : candidates(c, set));
  if (cut) { // the candidates made before the cut, finished as a whole set is: in canonical order, thinned
    dropped(*cut);
    MARBLE_CHECK_OK(canonicalOrder(*this, set, combine_.exact));
    MARBLE_CHECK_OK(thin(set, c));
  }
  return mlir::success();
}

// a dominates b when it is at least as good at every target size where b has values, in α, T, R, qubits and the
// Cliffords where the cost model counts them (CostModel.h: every resource the model weighs or reports), and efficient
// whenever b is. A size where a has no values and b has (a value past a budget, a route that does not apply) is one
// where a is not as good. Two candidates that share no size with values are not ordered, so both are kept. Counts
// too long to write out (Values::openCounts) are values too, compared exactly by their enclosures, as numbers are.
mlir::FailureOr<bool> Selector::dominates(const RealizationRef &a, const RealizationRef &b) {
  if (b->efficient && !a->efficient) {
    return false;
  }
  const std::optional<const Values *> va = values(a);
  const std::optional<const Values *> vb = values(b);
  if (!va || !vb) {
    return mlir::failure();
  }
  bool compared = false;
  for (const std::size_t k : targetOrder()) {
    MARBLE_CHECK(order, compareAt(a, b, **va, **vb, k));
    if (order->cut) {
      dropped(*order->cut); // a comparison the guard cut: both kept, with the refusal recorded
    }
    if (order->atLeast == SizeOrder::no) {
      return false;
    }
    compared = compared || order->atLeast == SizeOrder::yes;
  }
  return compared;
}

mlir::FailureOr<bool> Selector::covers(const RealizationRef &a, const RealizationRef &b) {
  MARBLE_CHECK(over, dominates(a, b));
  if (!*over || !countsClaimMore(*b, *a)) {
    return *over;
  }
  MARBLE_CHECK(back, dominates(b, a));
  return !*back; // tied, b claiming more: b stays
}

bool Selector::countsAreExact(const Realization &r, std::size_t k) {
  return r.values.has_value() && r.values->countsAreExactAt(k);
}

bool Selector::countsClaimMore(const Realization &p, const Realization &q) {
  // read without a size: a bound everywhere claims no more anywhere (an exact claim can still be weakened at a size,
  // where an undecided angle's rotations were kept as their bound: Values::countsAreExactAt)
  if (p.countClaim.boundAtEverySize()) {
    return false;
  }
  for (const std::size_t k : targetOrder()) {
    const auto claim = compareCountClaims(countsAreExact(p, k), countsAreExact(q, k));
    if (claim != 0) {
      return claim < 0;
    }
  }
  return false;
}

mlir::FailureOr<bool> Selector::dominatesAt(const RealizationRef &a, const RealizationRef &b, std::size_t k) {
  if (b->efficient && !a->efficient) {
    return false;
  }
  const std::optional<const Values *> va = values(a);
  const std::optional<const Values *> vb = values(b);
  if (!va || !vb) {
    return mlir::failure();
  }
  MARBLE_CHECK(order, compareAt(a, b, **va, **vb, k));
  return order->atLeast == SizeOrder::yes; // a cut comparison: not proved, so not dominated
}

mlir::FailureOr<std::vector<RealizationRef>> Selector::frontierAtSize(saturate::ClassId c, std::size_t k) {
  const std::vector<RealizationRef> &all = frontier(c);
  if (targets_.size() == 1) {
    return all; // selection already compared the members only at this size
  }
  std::vector<RealizationRef> out;
  for (const RealizationRef &m : all) {
    bool covered = false;
    for (const RealizationRef &n : all) {
      if (n == m) {
        continue;
      }
      MARBLE_CHECK(over, dominatesAt(n, m, k));
      if (!*over) {
        continue;
      }
      MARBLE_CHECK(back, dominatesAt(m, n, k));
      if (!*back) { // better there
        covered = true;
        break;
      }
      // equal there: the one whose counts are exact there (the ladder), else the one made first
      const auto claim = compareCountClaims(countsAreExact(*n, k), countsAreExact(*m, k));
      if (claim == 0 ? n->serial.value < m->serial.value : claim < 0) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      out.push_back(m);
    }
  }
  return out;
}

mlir::FailureOr<Selector::SizeComparison> Selector::compareAt(const RealizationRef &a, const RealizationRef &b,
                                                              const Values &p, const Values &q, std::size_t k) {
  math::ExactExprs &x = combine_.exact;
  if (!p.ordered(k) && q.ordered(k)) {
    return SizeComparison::of(SizeOrder::no);
  }
  if (!q.ordered(k)) {
    return SizeComparison::of(SizeOrder::unordered); // a size q has no values at
  }
  if (p.past[k] || q.past[k]) { // a count kept open: each of q's proved at least p's, in the size's scope
    bool atLeast = true;
    std::optional<math::Error> cut;
    if (mlir::failed(atSize(
            k,
            [&] {
              math::OpenIntegers counts(x);
              const Values::Counts mine = p.countsAt(k);
              const Values::Counts theirs = q.countsAt(k);
              for (const math::OpenInteger Values::Counts::*const count :
                   {&Values::Counts::t, &Values::Counts::r, &Values::Counts::qubits, &Values::Counts::cliffords}) {
                if (count == &Values::Counts::cliffords && !combine_.model.countsCliffords()) {
                  continue;
                }
                if (atLeast && counts.less(theirs.*count, mine.*count) != math::Truth::no) {
                  atLeast = false;
                }
              }
              return mlir::success();
            },
            &cut))) {
      return mlir::failure();
    }
    if (cut) {
      return SizeComparison{.atLeast = SizeOrder::no, .cut = std::move(cut)}; // not proved: the safe branch keeps both
    }
    if (!atLeast) {
      return SizeComparison::of(SizeOrder::no); // not proved: not dominated (the safe branch keeps both)
    }
  } else if (q.t[k] < p.t[k] || q.r[k] < p.r[k] || q.qubits[k] < p.qubits[k] ||
             (combine_.model.countsCliffords() && q.cliffords[k] < p.cliffords[k])) {
    return SizeComparison::of(SizeOrder::no);
  }
  // A smaller standalone peak can hide more permanent ancillas. The other branch needs its workspace
  // while those ancillas remain live. Retain the alternative if its replacement could raise that peak.
  if (couplingSummands_.contains(canonical(b->cls))) {
    if (p.past[k] || q.past[k]) {
      return SizeComparison::of(SizeOrder::no);
    }
    const auto left = registersAt(*a, k);
    const auto right = registersAt(*b, k);
    // not proved to keep at most as many ancillas: not as good
    if (!left || !right || math::OpenIntegers(x).less(right->ancillas, left->ancillas) != math::Truth::no) {
      return SizeComparison::of(SizeOrder::no);
    }
  }
  const Values::Open op = p.open[k];
  const Values::Open oq = q.open[k];
  if (op != Values::Open::none || oq != Values::Open::none) {
    // an open α is not known. A fallback's ranks after every known one: it dominates only the same bound, and
    // is dominated by counts. The diagonalization's (unordered) may be the least α: dominated and dominating only by
    // the same bound
    const bool unordered = op == Values::Open::unordered || oq == Values::Open::unordered;
    return (unordered || op == Values::Open::last) && p.alpha[k] != q.alpha[k] ? SizeComparison::of(SizeOrder::no)
                                                                               : SizeComparison::of(SizeOrder::yes);
  }
  const std::optional<Enclosure> &bp = p.alphaBounds[k];
  const std::optional<Enclosure> &bq = q.alphaBounds[k];
  if (bp.has_value() && bq.has_value() && bp->first > bq->second) {
    return SizeComparison::of(SizeOrder::no); // p's α is above q's, by their enclosures
  }
  // the exact comparison in the size's scope (Selector::atSize), as its prices: the work charged to the meter in
  // force the same whichever sizes were asked for; past its limit, not proved, so not dominated (the safe branch
  // keeps both)
  bool alphaAtMost = p.alpha[k] == q.alpha[k] || (bp.has_value() && bq.has_value() && bp->second < bq->first);
  std::optional<math::Error> cut;
  if (!alphaAtMost && mlir::failed(atSize(
                          k,
                          [&] {
                            alphaAtMost = x.less(p.alpha[k], q.alpha[k]) == math::Truth::yes ||
                                          x.equals(p.alpha[k], q.alpha[k]) == math::Truth::yes;
                            return mlir::success();
                          },
                          &cut))) {
    return mlir::failure();
  }
  if (cut) {
    return SizeComparison{.atLeast = SizeOrder::no, .cut = std::move(cut)};
  }
  return SizeComparison::of(alphaAtMost ? SizeOrder::yes
                                        : SizeOrder::no); // not proved: not dominated (the safe branch keeps both)
}

llvm::ArrayRef<RealizationRef> Selector::offers(saturate::ClassId c) const {
  const auto found = directOffers_.find(canonical(c));
  return found == directOffers_.end() ? llvm::ArrayRef<RealizationRef>{} : llvm::ArrayRef(found->second);
}

mlir::LogicalResult Selector::candidates(saturate::ClassId c, std::vector<RealizationRef> &result) {
  Frontier out;
  out.pricedOnlyStandalone_ = canonical(c) == canonical(root());
  const saturate::EGraph &graph = *seeded_.graph;
  // The comprehensions' leaves come first (the entry loader among them, which keeps selection total), then the
  // class's own candidates, compression and dense of its matrix, each in a share of the work left, which the other
  // e-nodes' combinators would otherwise spend first; a complete candidate also bounds those combinators' partial
  // sums. Then come those combinators.
  const std::vector<saturate::NodeId> nodes(graph.nodes(c).begin(), graph.nodes(c).end());
  const auto each = [&](bool comprehensions) {
    for (const saturate::NodeId n : nodes) {
      if ((graph.node(n).kind == normalize::Kind::comp) == comprehensions && mlir::failed(nodeCandidates(c, n, out))) {
        return mlir::failure();
      }
    }
    return mlir::success();
  };
  // a failure (a cut of an exploration class's optional candidates) keeps the candidates made before it, as optional
  // promises
  const auto fail = [&] {
    result = std::move(out).release();
    return mlir::failure();
  };
  if (mlir::failed(each(true))) {
    return fail();
  }
  bool built = false;
  if (mlir::failed(optional([&]() -> mlir::LogicalResult {
        mlir::FailureOr<bool> made = compressed(c, out);
        built = mlir::succeeded(made) && *made;
        return mlir::failure(mlir::failed(made));
      })) ||
      mlir::failed(optional([&] { return densed(c, built, out); })) || mlir::failed(each(false)) ||
      mlir::failed(optional([&] { return couplings(c, out); }))) {
    return fail();
  }
  result = std::move(out).release();
  MARBLE_CHECK_OK(canonicalOrder(*this, result, combine_.exact));
  return thin(result, c);
}

mlir::FailureOr<bool> Selector::improves(const std::vector<RealizationRef> &before,
                                         const std::vector<RealizationRef> &after) {
  for (const RealizationRef &a : after) {
    bool covered = false;
    for (const RealizationRef &b : before) {
      MARBLE_CHECK(d, covers(b, a)); // as the frontier filter keeps: a tied member claiming exact counts is a gain
      if (*d) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      return true;
    }
  }
  return false;
}

mlir::LogicalResult Selector::run() {
  MARBLE_CHECK_OK(findSiteBlocks());
  MARBLE_CHECK_OK(findCouplingSummands());
  // Pricing can add an auxiliary class. Keep the selection order of the graph that started this pass.
  const auto components = seeded_.graph->components();
  findPrivateParts();
  for (const auto &component : components) {
    if (component.size() == 1 && isPrivatePart(component.front())) {
      continue; // priced where its sum is (priceParts), or whole where something else reads it (frontier)
    }
    // A component of several classes is a cycle: a class priced before another it reads saw none of that one's
    // candidates. So the component is priced again, from the frontiers the previous pass left, until no class's
    // frontier gains a candidate the previous one does not dominate. Each pass prices from frontiers that dominate the
    // last pass's, so a frontier only gains, and after k passes a class holds every candidate whose derivation meets
    // at most k classes of the component on a path. A derivation meeting a class twice contains a derivation of that
    // class and is not cheaper (a combinator's costs grow with its parts'), so |component| passes suffice
    // (Bellman–Ford's bound), each pricing the component once.
    const std::set<std::uint32_t> members = [&] {
      std::set<std::uint32_t> out;
      for (const saturate::ClassId c : component) {
        out.insert(seeded_.graph->find(c).value);
      }
      return out;
    }();
    for (std::size_t pass = 0; pass < component.size(); ++pass) {
      if (pass > 0) {
        ++passes_;
        std::erase_if(others_, [&](const auto &entry) { return members.contains(std::get<0>(entry.first)); });
      }
      bool gained = false;
      for (const saturate::ClassId c : component) {
        std::vector<RealizationRef> set;
        MARBLE_CHECK_OK(priced(c, set));
        if (wholePartFailed_) {
          return mlir::failure(); // a part's whole frontier, asked for on the way, was refused: its diagnostic is out
        }
        std::vector<RealizationRef> &frontier = frontiers_[seeded_.graph->find(c).value];
        MARBLE_CHECK(more, component.size() > 1 ? improves(frontier, set) : mlir::FailureOr<bool>(false));
        gained = gained || *more;
        frontier = std::move(set);
      }
      if (!gained) {
        break;
      }
    }
  }
  const std::optional<RealizationRef> base = baseline(seeded_.normal, {});
  if (!base) {
    return mlir::failure();
  }
  std::vector<RealizationRef> &root = frontiers_[seeded_.graph->find(seeded_.root).value];
  mlir::FailureOr<Frontier> rooted = adopt(std::move(root));
  if (mlir::failed(rooted) || mlir::failed(keep(*rooted, *base))) {
    return mlir::failure();
  }
  root = std::move(*rooted).release();
  return canonicalOrder(*this, root, combine_.exact);
}

} // namespace marble::select
