// The headlines (Selection.h's best, headlines): the least α, ties by the cost model's cost (CostModel.h: T + R by
// default), and the least α·cost, ties by α, among the results certified efficient, or among all. A member is chosen
// over another only where its order is proved. The key is compared at the first size both have values, a tie there at
// the next, before the tie-break; where they share none, the one priced further (Values::HowPriced). A headline is a
// result priced at some size: where none is, the compilation is refused.

#include <map>
#include <optional>
#include <string>

#include "Selection.h"
#include "SelectionContent.h"
#include "SelectionOrder.h"
#include "marble/Support/Check.h"

namespace marble::select {

math::Truth beforeWithoutSharedSize(const Values &a, const Values &b, bool cost, llvm::ArrayRef<std::size_t> order,
                                    math::ExactExprs &x) {
  const Values::HowPriced pa = a.howPriced();
  const Values::HowPriced pb = b.howPriced();
  if (pa != pb) {
    return pa > pb ? math::Truth::yes : math::Truth::unknown;
  }
  // priced alike: the least α is still ordered where both α alone were priced (the costs past a budget)
  for (const std::size_t k : order) {
    if (cost || k >= a.alphaOnly.size() || k >= b.alphaOnly.size()) {
      continue;
    }
    if (a.alphaOnly[k] && b.alphaOnly[k] && x.less(a.alpha[k], b.alpha[k]) == math::Truth::yes) {
      return math::Truth::yes;
    }
  }
  return math::Truth::unknown;
}

mlir::FailureOr<RealizationRef> Selector::best(const std::vector<RealizationRef> &set, bool cost,
                                               std::vector<RealizationRef> *unproved) {
  RealizationRef out;
  // the efficient mark among the members with values at some size: a route that applies at no target size (no values
  // anywhere) does not exclude those that apply
  const auto valued = [&](const RealizationRef &p) {
    const std::optional<const Values *> v = values(p);
    return v && (*v)->howPriced() == Values::HowPriced::values;
  };
  // the targets by their values, so what is compared at the first size, or in turn, never depends on the request order
  const llvm::ArrayRef<std::size_t> order = targetOrder();
  const bool anyEfficient =
      std::ranges::any_of(set, [&](const RealizationRef &p) { return p->efficient && valued(p); });
  math::ExactExprs &x = combine_.exact;
  const CostModel &model = combine_.model;
  // the model's cost at a target size, and α times it: exact, made once per member and size within a call (a product
  // of a sum of roots is distributed over its terms, too dear to rebuild at each comparison), and its enclosure, α's
  // times the cost rounded outward, which orders two keys without building either product
  const auto costAt = [&](const Values &v, std::size_t k) { return model.cost(v.t[k], v.r[k], v.cliffords[k]); };
  std::map<std::pair<const Values *, std::size_t>, math::XId> products;
  const auto priced = [&](const Values &v, std::size_t k) {
    const auto [at, made] = products.try_emplace(std::pair(&v, k), math::XId{});
    if (made) {
      at->second = x.mul(v.alpha[k], x.number(math::Rational(costAt(v, k))));
    }
    return at->second;
  };
  // α·cost's enclosure: α's ends times the cost (an integer ≥ 0), exactly
  const auto pricedBounds = [&](const Values &v, std::size_t k) -> std::optional<Enclosure> {
    if (!v.alphaBounds[k]) {
      return std::nullopt;
    }
    const math::Dyadic c = math::Dyadic::of(costAt(v, k));
    const auto &[lo, hi] = *v.alphaBounds[k];
    return Enclosure(math::Dyadic::product(lo, c, math::Dyadic::kExact, math::Dyadic::Round::down),
                     math::Dyadic::product(hi, c, math::Dyadic::kExact, math::Dyadic::Round::up));
  };
  // whether a is before b by the rule at the first size both have values: yes, no (b before or tied), or unknown where
  // no order is proved or no size has both
  const auto before = [&](const Values &a, const Values &b) {
    const std::optional<std::size_t> shared = firstShared(a, b, order);
    if (!shared) { // a member priced further first: values somewhere, then α alone, then nowhere
      return beforeWithoutSharedSize(a, b, cost, order, x);
    }
    const std::size_t k = *shared;
    const Values::Open oa = a.open[k];
    const Values::Open ob = b.open[k];
    if (oa != Values::Open::none || ob != Values::Open::none) {
      if (oa == Values::Open::unordered || ob == Values::Open::unordered) {
        return math::Truth::unknown; // the diagonalization's sum is open at this size: its order is not proved (the
                                     // pick is the earlier)
      }
      // a fallback's: a known α before a found one; two found ones by the cost, their α unknown
      if (oa != ob) {
        return ob == Values::Open::last ? math::Truth::yes : math::Truth::no;
      }
      return costAt(a, k) < costAt(b, k) ? math::Truth::yes : math::Truth::no;
    }
    // the rule's key at the first size both have values, a tie there decided at the next such size, and so on; tied at
    // every shared size, the tie-break at the first (α = m² and α = m(m+1)/2 tie at m = 1 only). Two keys whose
    // enclosures are disjoint are ordered by them, as the exact comparison would order them.
    const auto rule = [&](const auto &key, const auto &bounds, auto tie) {
      for (const std::size_t j : order.drop_front(std::ranges::find(order, k) - order.begin())) {
        if (j >= a.past.size() || j >= b.past.size() || a.past[j] || b.past[j]) {
          continue;
        }
        const std::optional<Enclosure> bu = bounds(a, j);
        const std::optional<Enclosure> bv = bounds(b, j);
        if (bu && bv && (bu->second < bv->first || bv->second < bu->first)) {
          return bu->second < bv->first ? math::Truth::yes : math::Truth::no;
        }
        const math::XId u = key(a, j);
        const math::XId v = key(b, j);
        if (x.less(u, v) == math::Truth::yes) {
          return math::Truth::yes;
        }
        if (x.equals(u, v) != math::Truth::yes) {
          return x.less(v, u) == math::Truth::yes ? math::Truth::no : math::Truth::unknown;
        }
      }
      return tie();
    };
    if (cost) {
      return rule(priced, pricedBounds, [&] {
        return x.less(a.alpha[k], b.alpha[k]) == math::Truth::yes ? math::Truth::yes : math::Truth::no;
      });
    }
    return rule([](const Values &v, std::size_t j) { return v.alpha[j]; },
                [](const Values &v, std::size_t j) { return v.alphaBounds[j]; },
                [&] { return costAt(a, k) < costAt(b, k) ? math::Truth::yes : math::Truth::no; });
  };
  // p before q in the keys after the headline's own (the ladder): qubits, exact counts before upper bounds,
  // then T (with the cost tied, its split between T and R), the Cliffords where the model counts them, gates (each size
  // they both have values at, in order), then circuit content.
  SelectionContent content(x, *seeded_.terms);
  const auto tieBreak = [&](const Values &a, const Values &b, const Realization &ra, const Realization &rb) {
    for (const std::size_t k : order) {
      if (k >= a.past.size() || k >= b.past.size() || a.past[k] || b.past[k]) {
        continue;
      }
      const auto compare = [&]<Coordinate coordinate>() -> std::partial_ordering {
        if constexpr (coordinate == Coordinate::qubits) {
          return a.qubits[k] <=> b.qubits[k];
        } else if constexpr (coordinate == Coordinate::exactCounts) {
          return countsAreExact(ra, k) <=> countsAreExact(rb, k);
        } else if constexpr (coordinate == Coordinate::tGates) {
          return a.t[k] <=> b.t[k];
        } else if constexpr (coordinate == Coordinate::cliffords) {
          return model.countsCliffords() ? a.cliffords[k] <=> b.cliffords[k] : std::strong_ordering::equal;
        } else {
          static_assert(coordinate == Coordinate::gates);
          return a.gates[k] <=> b.gates[k];
        }
      };
      const auto comparison = compareHeadlineTies(compare);
      if (comparison != 0) {
        return comparison < 0;
      }
    }
    return content.compare(ra, rb) < 0;
  };
  for (const RealizationRef &p : set) {
    if (anyEfficient && !p->efficient) {
      continue;
    }
    if (out == nullptr) {
      out = p;
      continue;
    }
    const std::optional<const Values *> vp = values(p);
    const std::optional<const Values *> vb = values(out);
    if (!vp || !vb) {
      return mlir::failure();
    }
    // before p, or neither before the other (tied in every key the rule reads): fewer qubits, then fewer gates, then
    // structural content decides the final tie.
    if (before(**vp, **vb) == math::Truth::yes ||
        (before(**vp, **vb) == math::Truth::no && before(**vb, **vp) == math::Truth::no &&
         tieBreak(**vp, **vb, *p, *out))) {
      out = p;
    }
  }
  if (unproved != nullptr && out != nullptr) { // the results whose order against the one chosen is not proved
    const std::optional<const Values *> vb = values(out);
    if (!vb) {
      return mlir::failure();
    }
    for (const RealizationRef &p : set) {
      if (p == out || (anyEfficient && !p->efficient)) {
        continue;
      }
      const std::optional<const Values *> vp = values(p);
      if (!vp) {
        return mlir::failure();
      }
      // or two fallbacks' found α, ordered by their costs, which proves no α the least
      const std::optional<std::size_t> k = firstShared(**vp, **vb, order);
      const bool found = k && (*vp)->open[*k] == Values::Open::last && (*vb)->open[*k] == Values::Open::last &&
                         (*vp)->alpha[*k] != (*vb)->alpha[*k];
      if (found || (before(**vp, **vb) == math::Truth::unknown && before(**vb, **vp) == math::Truth::unknown)) {
        unproved->push_back(p);
      }
    }
  }
  return out;
}

mlir::FailureOr<std::optional<Selector::NoResultPriced>> Selector::whyNoResultIsPriced() {
  std::optional<NoResultPriced> firstByBudget; // the first reason a budget gave
  std::optional<NoResultPriced> firstByRoute;  // the first result's route's own reason at the first size
  for (const RealizationRef &p : result()) {
    MARBLE_CHECK(v, values(p));
    if ((*v)->howPriced() != Values::HowPriced::nowhere) {
      return std::optional<NoResultPriced>();
    }
    for (const std::size_t k : targetOrder_) {             // priced at none: each size has its reason
      const bool stoppedByBudget = !missingPriceAt(*p, k); // not the route's own missing price there
      std::optional<NoResultPriced> &first = stoppedByBudget ? firstByBudget : firstByRoute;
      if (!first) {
        first = NoResultPriced{.reason = *(*v)->past[k], .stoppedByBudget = stoppedByBudget};
      }
    }
  }
  return firstByBudget ? firstByBudget : firstByRoute;
}

mlir::FailureOr<Selector::Headlines> Selector::headlines() {
  // A budget can stop every result's pricing at every size: the meter a size's pricing begins in has refused already
  // (the compilation's own, or a candidate's recipe, as just above the least budget that compiles), or the size's own
  // work runs out. No headline could report a number, so the compilation is refused, loud, with that budget's advice;
  // where the routes' own reasons stopped every result, with the first of them, which names no setting.
  MARBLE_CHECK(unpriced, whyNoResultIsPriced());
  if (*unpriced) {
    mlir::InFlightDiagnostic refusal = mlir::emitError(seeded_.terms->here())
                                       << "cannot price any result at a requested size: ";
    if ((*unpriced)->stoppedByBudget) {
      return refusal << (*unpriced)->reason;
    }
    return refusal << "the route of every result is excluded or undecided there (the first's reason: "
                   << (*unpriced)->reason << ")";
  }
  Headlines out;
  mlir::FailureOr<RealizationRef> alpha = best(result(), false, &out.alphaUnproved);
  mlir::FailureOr<RealizationRef> cost = best(result(), true, &out.costUnproved);
  if (mlir::failed(alpha) || mlir::failed(cost)) {
    return mlir::failure();
  }
  out.alpha = *alpha;
  out.cost = *cost;
  return out;
}

mlir::FailureOr<RealizationRef> Selector::nextOnLadder(llvm::ArrayRef<const Realization *> refused, bool cost) {
  std::vector<RealizationRef> left;
  for (const RealizationRef &p : result()) {
    if (!llvm::is_contained(refused, p.get()) && !p->excludedAtEverySize()) {
      left.push_back(p);
    }
  }
  if (left.empty()) {
    return RealizationRef();
  }
  return best(left, cost);
}

} // namespace marble::select
